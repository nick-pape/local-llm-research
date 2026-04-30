// vLLM proxy: caps max_tokens, forces temperature, retries on Harmony errors
const http = require('http');
const fs = require('fs');

const VLLM_HOST = '127.0.0.1';
const PROXY_PORT = 8001;
const MAX_TOKENS_CAP = 8192;
const MAX_RETRIES = 2;
const RETRY_DELAY_MS = 500;

// Qwen3.6 recommended sampling profiles (from model card)
//   CODING  — thinking mode, precise coding tasks (WebDev, agentic): temp=0.6, top_p=0.95, top_k=20, presence_penalty=0.0
//   GENERAL — thinking mode, general tasks:                           temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5
//   INSTRUCT— non-thinking / instruct mode:                          temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
// We use CODING as the default since our primary use case is agentic coding via OpenCode.
const QWEN3_DEFAULTS = { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 0.0 };

// Backend routing: model name → port (for models on non-default ports)
const BACKENDS = {};
const DEFAULT_BACKEND_PORT = 8000; // all models share port 8000 (one at a time)

// Models that use llama.cpp server (different chat_template_kwargs than vLLM)
const LLAMACPP_MODELS = new Set(['llamacpp/qwen36', 'qwen36', 'qwen36-llama', 'qwen36-fate']);

// ---------------------------------------------------------------------------
// Slot affinity: pin each OpenCode session to a dedicated llama.cpp slot.
//
// llama.cpp runs with --parallel 4. Each slot has its own KV cache + DeltaNet
// SSM state. When the same slot handles consecutive turns of the same session,
// it only needs to process NEW tokens — the full conversation history is already
// cached in the slot. Without affinity, agents share slots randomly and each
// turn re-prefills the entire 10K+ token history from scratch.
//
// OpenCode sends:
//   x-session-affinity: <sessionId>   — unique per OpenCode session
//   x-parent-session-id: <parentId>   — subagents only; we give each session
//                                        its own slot (subagents don't share
//                                        parent slot — different history would
//                                        corrupt parent's KV state on resume).
// ---------------------------------------------------------------------------
const NUM_SLOTS = 4;
const EPHEMERAL_SLOT = NUM_SLOTS - 1; // last slot reserved for title-gen and other short-lived requests
// slots[i] = { sessionId, lastUsed, inFlight }
const slots = Array.from({ length: NUM_SLOTS }, (_, i) => ({
  slotId: i, sessionId: null, lastUsed: 0, inFlight: 0,
}));

// Detect ephemeral requests (title generator, etc.) that would trash a session's KV cache.
// These get routed to EPHEMERAL_SLOT instead of the session's pinned slot.
function isEphemeralRequest(json) {
  if (!json.messages || json.messages.length === 0) return false;
  const sys = json.messages[0];
  if (sys.role !== 'system') return false;
  const content = typeof sys.content === 'string' ? sys.content : '';
  return content.includes('title generator') || content.length < 500;
}

function assignSlot(sessionId) {
  // Existing session — reuse its slot
  const existing = slots.find(s => s.sessionId === sessionId);
  if (existing) {
    existing.lastUsed = Date.now();
    console.log(`[affinity] ${sessionId.slice(0, 8)} → slot ${existing.slotId} (reuse)`);
    return existing.slotId;
  }

  // Free slot (never used or vacated) — exclude ephemeral slot
  const free = slots.find(s => s.sessionId === null && s.slotId !== EPHEMERAL_SLOT);
  if (free) {
    free.sessionId = sessionId;
    free.lastUsed  = Date.now();
    console.log(`[affinity] ${sessionId.slice(0, 8)} → slot ${free.slotId} (free)`);
    return free.slotId;
  }

  // All slots occupied — evict LRU idle slot (inFlight === 0), exclude ephemeral slot
  const idle = slots.filter(s => s.inFlight === 0 && s.slotId !== EPHEMERAL_SLOT).sort((a, b) => a.lastUsed - b.lastUsed);
  if (idle.length > 0) {
    const victim = idle[0];
    console.log(`[affinity] ${sessionId.slice(0, 8)} → slot ${victim.slotId} (evicted ${victim.sessionId.slice(0, 8)})`);
    victim.sessionId = sessionId;
    victim.lastUsed  = Date.now();
    return victim.slotId;
  }

  // All 4 slots busy — fall back to unpinned (llama.cpp picks)
  console.log(`[affinity] ${sessionId.slice(0, 8)} → unassigned (all slots busy)`);
  return -1;
}

function slotStart(slotId) {
  if (slotId >= 0) slots[slotId].inFlight++;
}

function slotDone(slotId) {
  if (slotId >= 0 && slots[slotId].inFlight > 0) slots[slotId].inFlight--;
}

function getBackendPort(model) {
  return BACKENDS[model] || DEFAULT_BACKEND_PORT;
}

function getModelFamily(model) {
  if (!model) return 'qwen3';
  if (model === 'gpt-oss') return 'gpt-oss';
  return 'qwen3';
}

function injectReasoning(messages, level) {
  if (!Array.isArray(messages) || messages.length === 0) return messages;
  const tag = `Reasoning: ${level}`;
  // Check if any system message already has a reasoning directive
  const hasReasoning = messages.some(m =>
    m.role === 'system' && typeof m.content === 'string' && /reasoning:\s*(low|medium|high)/i.test(m.content)
  );
  if (hasReasoning) return messages;
  // Append to first system message, or prepend a new one
  const sysIdx = messages.findIndex(m => m.role === 'system');
  if (sysIdx >= 0) {
    messages[sysIdx].content = messages[sysIdx].content + '\n' + tag;
  } else {
    messages.unshift({ role: 'system', content: tag });
  }
  return messages;
}

function rewriteBody(bodyStr) {
  if (!bodyStr) return bodyStr;
  try {
    const json = JSON.parse(bodyStr);
    if (json.max_tokens && json.max_tokens > MAX_TOKENS_CAP) {
      console.log(`[proxy] Capping max_tokens: ${json.max_tokens} -> ${MAX_TOKENS_CAP}`);
      json.max_tokens = MAX_TOKENS_CAP;
    }
    const modelFamily = getModelFamily(json.model);
    // Inject reasoning level into system prompt (GPT-OSS/Harmony only)
    if (modelFamily === 'gpt-oss' && json.messages) {
      json.messages = injectReasoning(json.messages, 'high');
    }
    // Qwen3 sampling defaults: apply CODING profile when client hasn't set params
    if (modelFamily === 'qwen3') {
      if (json.temperature === undefined || json.temperature === null) json.temperature = QWEN3_DEFAULTS.temperature;
      if (json.top_p === undefined || json.top_p === null) json.top_p = QWEN3_DEFAULTS.top_p;
      if (json.top_k === undefined || json.top_k === null) json.top_k = QWEN3_DEFAULTS.top_k;
      if (json.presence_penalty === undefined || json.presence_penalty === null) json.presence_penalty = QWEN3_DEFAULTS.presence_penalty;
    }
    // Qwen3 thinking: llama.cpp uses enable_thinking, vLLM uses thinking_budget
    // preserve_thinking=true keeps <think> blocks from prior turns in context,
    // reducing redundant reasoning and improving KV cache utilization in agentic sessions.
    if (modelFamily === 'qwen3' && json.chat_template_kwargs === undefined) {
      if (LLAMACPP_MODELS.has(json.model)) {
        json.chat_template_kwargs = { enable_thinking: true, preserve_thinking: true };
        console.log(`[proxy] ${json.model} → llamacpp path (enable_thinking+preserve_thinking)`);
      } else {
        json.chat_template_kwargs = { thinking_budget: 512 };
        console.log(`[proxy] ${json.model} → vllm path (thinking_budget:512)`);
      }
    }
    return JSON.stringify(json);
  } catch (e) {
    return bodyStr;
  }
}

function isStreamRequest(bodyStr) {
  try { return JSON.parse(bodyStr).stream === true; } catch { return false; }
}

function forwardRequest(clientReq, bodyStr, port) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    const proxyReq = http.request({
      hostname: VLLM_HOST,
      port,
      path: clientReq.url,
      method: clientReq.method,
      headers: {
        ...clientReq.headers,
        'content-length': Buffer.byteLength(bodyStr),
        host: `${VLLM_HOST}:${port}`,
      },
    }, (proxyRes) => {
      proxyRes.on('data', chunk => chunks.push(chunk));
      proxyRes.on('end', () => {
        resolve({ statusCode: proxyRes.statusCode, headers: proxyRes.headers, body: Buffer.concat(chunks) });
      });
    });
    proxyReq.on('error', reject);
    proxyReq.write(bodyStr);
    proxyReq.end();
  });
}

const REQUEST_LOG = 'C:\\Users\\nickp\\proxy-requests.jsonl';
let reqSeq = 0;

// Claude Sonnet 4 pricing ($/million tokens)
const SONNET_INPUT_PER_M  = 3.00;
const SONNET_OUTPUT_PER_M = 15.00;

function injectCost(responseBody) {
  try {
    const json = JSON.parse(responseBody);
    if (json.usage && json.usage.prompt_tokens != null && json.usage.completion_tokens != null) {
      const inputCost  = (json.usage.prompt_tokens     / 1_000_000) * SONNET_INPUT_PER_M;
      const outputCost = (json.usage.completion_tokens / 1_000_000) * SONNET_OUTPUT_PER_M;
      json.usage.cost_usd         = parseFloat((inputCost + outputCost).toFixed(6));
      json.usage.cost_input_usd   = parseFloat(inputCost.toFixed(6));
      json.usage.cost_output_usd  = parseFloat(outputCost.toFixed(6));
      json.usage.cost_model       = 'claude-sonnet-4';
    }
    return JSON.stringify(json);
  } catch {
    return responseBody;
  }
}

function logRequestBody(bodyStr, headers) {
  try {
    const parsed = JSON.parse(bodyStr);
    const entry = { seq: ++reqSeq, ts: new Date().toISOString(), headers, ...parsed };
    fs.appendFileSync(REQUEST_LOG, JSON.stringify(entry) + '\n');
  } catch {}
}

const server = http.createServer((clientReq, clientRes) => {
  let body = [];

  clientReq.on('data', chunk => body.push(chunk));
  clientReq.on('end', async () => {
    let bodyStr = Buffer.concat(body).toString();

    let slotId = -1;

    if (clientReq.headers['content-type']?.includes('application/json')) {
      bodyStr = rewriteBody(bodyStr);

      // Slot affinity: inject id_slot for llamacpp models that carry a session header
      const sessionId = clientReq.headers['x-session-affinity'];
      if (sessionId) {
        try {
          const json = JSON.parse(bodyStr);
          if (LLAMACPP_MODELS.has(json.model)) {
            if (isEphemeralRequest(json)) {
              slotId = EPHEMERAL_SLOT;
              console.log(`[affinity] ${sessionId.slice(0, 8)} → slot ${slotId} (ephemeral)`);
            } else {
              slotId = assignSlot(sessionId);
            }
            if (slotId >= 0) {
              json.id_slot = slotId;
              bodyStr = JSON.stringify(json);
            }
          }
        } catch {}
      }

      if (clientReq.url.includes('/chat/completions')) logRequestBody(bodyStr, clientReq.headers);
    }

    let model;
    try { model = JSON.parse(bodyStr).model; } catch {}
    const backendPort = getBackendPort(model);

    // For streaming requests, pipe directly (can't buffer for retry)
    if (isStreamRequest(bodyStr)) {
      slotStart(slotId);
      const proxyReq = http.request({
        hostname: VLLM_HOST,
        port: backendPort,
        path: clientReq.url,
        method: clientReq.method,
        headers: {
          ...clientReq.headers,
          'content-length': Buffer.byteLength(bodyStr),
          host: `${VLLM_HOST}:${backendPort}`,
        },
      }, (proxyRes) => {
        clientRes.writeHead(proxyRes.statusCode, proxyRes.headers);
        proxyRes.pipe(clientRes, { end: true });
        proxyRes.on('end', () => slotDone(slotId));
      });
      proxyReq.on('error', (err) => {
        slotDone(slotId);
        console.error('[proxy] Stream error:', err.message);
        clientRes.writeHead(502);
        clientRes.end('Bad Gateway');
      });
      proxyReq.write(bodyStr);
      proxyReq.end();
      return;
    }

    // Non-streaming: retry on 5xx / Harmony errors
    slotStart(slotId);
    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
      try {
        const res = await forwardRequest(clientReq, bodyStr, backendPort);
        if (res.statusCode >= 500 && attempt < MAX_RETRIES) {
          const errBody = res.body.toString().slice(0, 200);
          console.log(`[proxy] Attempt ${attempt}/${MAX_RETRIES} got ${res.statusCode}: ${errBody}`);
          console.log(`[proxy] Retrying in ${RETRY_DELAY_MS}ms...`);
          await new Promise(r => setTimeout(r, RETRY_DELAY_MS));
          continue;
        }
        let responseBody = res.body.toString();
        if (res.statusCode === 200 && res.headers['content-type']?.includes('application/json')) {
          responseBody = injectCost(responseBody);
        }
        const outBuf = Buffer.from(responseBody);
        clientRes.writeHead(res.statusCode, { ...res.headers, 'content-length': outBuf.byteLength });
        clientRes.end(outBuf);
        slotDone(slotId);
        return;
      } catch (err) {
        if (attempt < MAX_RETRIES) {
          console.error(`[proxy] Attempt ${attempt} error: ${err.message}, retrying...`);
          await new Promise(r => setTimeout(r, RETRY_DELAY_MS));
          continue;
        }
        slotDone(slotId);
        console.error('[proxy] All retries failed:', err.message);
        clientRes.writeHead(502);
        clientRes.end('Bad Gateway');
        return;
      }
    }
  });
});

// ---------------------------------------------------------------------------
// Prewarm: prefill system prompt into all slots on startup.
// Reads the system prompt from a JSON file: { "model": "...", "messages": [...] }
// or a plain text file (treated as system message content).
// Requires patched llama.cpp with id_slot support in /v1/chat/completions.
// Without the patch, only the first slot will be warmed (LCP reuses it).
// ---------------------------------------------------------------------------
const PREWARM_FILE = process.env.PREWARM_FILE || 'C:\\Users\\nickp\\prewarm.json';

async function prewarmSlots() {
  let prewarmBody;
  try {
    const raw = fs.readFileSync(PREWARM_FILE, 'utf8');
    try {
      // JSON file: expect { model, messages, ... }
      prewarmBody = JSON.parse(raw);
    } catch {
      // Plain text: wrap as system message
      prewarmBody = {
        model: [...LLAMACPP_MODELS][0],
        messages: [
          { role: 'system', content: raw },
          { role: 'user', content: 'hi' },
        ],
      };
    }
  } catch {
    console.log(`[prewarm] No prewarm file at ${PREWARM_FILE}, skipping`);
    return;
  }

  // Ensure chat_template_kwargs match real requests (same tokenization = same KV)
  if (!prewarmBody.chat_template_kwargs && LLAMACPP_MODELS.has(prewarmBody.model)) {
    prewarmBody.chat_template_kwargs = { enable_thinking: true, preserve_thinking: true };
  }

  const msgChars = JSON.stringify(prewarmBody.messages).length;
  console.log(`[prewarm] Loaded ${PREWARM_FILE} (${msgChars} chars, model=${prewarmBody.model})`);

  for (let i = 0; i < NUM_SLOTS; i++) {
    if (i === EPHEMERAL_SLOT) {
      console.log(`[prewarm] Skipping slot ${i} (ephemeral)`);
      continue;
    }
    const body = JSON.stringify({
      ...prewarmBody,
      id_slot: i,
      max_tokens: 1,
      stream: false,
    });

    console.log(`[prewarm] Warming slot ${i}...`);
    const start = Date.now();

    try {
      await new Promise((resolve, reject) => {
        const req = http.request({
          hostname: VLLM_HOST,
          port: DEFAULT_BACKEND_PORT,
          path: '/v1/chat/completions',
          method: 'POST',
          headers: { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) },
        }, (res) => {
          let data = '';
          res.on('data', chunk => data += chunk);
          res.on('end', () => {
            const elapsed = ((Date.now() - start) / 1000).toFixed(1);
            console.log(`[prewarm] Slot ${i} done (${elapsed}s, status ${res.statusCode})`);
            resolve();
          });
        });
        req.on('error', reject);
        req.write(body);
        req.end();
      });
    } catch (err) {
      console.log(`[prewarm] Slot ${i} failed: ${err.message}`);
    }
  }

  console.log('[prewarm] All slots warmed');
}

server.listen(PROXY_PORT, '0.0.0.0', () => {
  console.log(`[proxy] vLLM proxy listening on http://0.0.0.0:${PROXY_PORT}`);
  console.log(`[proxy] default backend: http://${VLLM_HOST}:${DEFAULT_BACKEND_PORT}`);
  console.log(`[proxy] model routes: ${JSON.stringify(BACKENDS)}`);
  console.log(`[proxy] max_tokens=${MAX_TOKENS_CAP} | retries=${MAX_RETRIES} | slots=${NUM_SLOTS}`);
  // Prewarm after server is ready (non-blocking)
  prewarmSlots().catch(err => console.log(`[prewarm] Error: ${err.message}`));
});
