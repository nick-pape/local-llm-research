// llama.cpp / vLLM proxy
//   - routes by model name → {server APEX (Pro 4500), local 9B (3090)}
//   - per-backend slot affinity (server: 4 slots, local: 2)
//   - ephemeral slot per backend for title-maker / short prompts
//   - max_tokens cap, Qwen3 sampling defaults, llama.cpp thinking_kwargs
//   - logs full requests to ~/proxy-requests.jsonl
//   - injects equivalent-cost-on-Anthropic in usage metadata
//   - prewarm slots from a system-prompt file on startup
const http = require('http');
const fs = require('fs');

const PROXY_PORT = 8001;
const MAX_TOKENS_CAP = 8192;
const MAX_RETRIES = 2;
const RETRY_DELAY_MS = 500;

// Qwen3.x recommended sampling profiles (from model card):
//   CODING  — thinking, precise (WebDev, agentic):  temp=0.6, top_p=0.95, top_k=20, presence_penalty=0.0
//   GENERAL — thinking, general:                    temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5
//   INSTRUCT— non-thinking / instruct:              temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
// Default to CODING — primary use case is agentic coding via OpenCode.
const QWEN3_DEFAULTS = { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 0.0 };

// ---------------------------------------------------------------------------
// Backends. Each model maps to a backend descriptor with its slot count.
//
//   qwen36-apex → server (docker.pape.house, Pro 4500, 4 slots)
//   qwen35-9b   → local desktop (3090, 2 slots)
//
// Adding a new model = add a row here. Slot affinity is bookkept per-backend,
// so different slot counts don't interfere with each other.
// ---------------------------------------------------------------------------
// Each backend: host/port + slot count + per-backend prewarm file. Each prewarm
// file's system prompt MUST match the OpenCode-injected model name for that
// backend's primary model (TODO: ~/src/papecode — rip the model name out of
// the system prompt so a single prewarm works across model swaps).
const BACKENDS = {
  server: {
    name: 'server', host: '20.0.0.10', port: 11434, slots: 4,
    prewarmFile: 'C:\\Users\\nickp\\prewarm-qwen36-apex.json',
  },
  local: {
    name: 'local',  host: '127.0.0.1', port: 8000,  slots: 2,
    prewarmFile: 'C:\\Users\\nickp\\prewarm-qwen35-9b.json',
  },
};
const MODEL_TO_BACKEND = {
  'qwen36-apex': BACKENDS.server,
  'qwen35-9b':   BACKENDS.local,
};
const DEFAULT_BACKEND = BACKENDS.server;

// All current models are Qwen3 family on llama.cpp servers.
const LLAMACPP_MODELS = new Set(Object.keys(MODEL_TO_BACKEND));

function getBackend(model) {
  return MODEL_TO_BACKEND[model] || DEFAULT_BACKEND;
}

// ---------------------------------------------------------------------------
// Slot affinity (per-backend).
//
// llama.cpp gives each parallel slot its own KV cache. Pinning an OpenCode
// session to a stable slot means subsequent turns reuse the cached prefix
// instead of re-prefilling the entire history. Without affinity, agents
// share slots randomly and every turn re-prefills 10K+ tokens from scratch.
//
// OpenCode sends `x-session-affinity: ses_xxx` per session.
//
// Each backend has its own slot table with its own ephemeral slot
// (= last slot of that backend). Ephemeral slot serves title-maker /
// short-lived requests so they don't trash a session's pinned KV.
// ---------------------------------------------------------------------------
const slotTables = {};
for (const be of Object.values(BACKENDS)) {
  slotTables[be.name] = Array.from({ length: be.slots }, (_, i) => ({
    slotId: i, sessionId: null, lastUsed: 0, inFlight: 0,
  }));
}

function ephemeralSlot(backend) { return backend.slots - 1; }

function assignSlot(backend, sessionId) {
  const slots = slotTables[backend.name];
  const ephem = ephemeralSlot(backend);

  // Existing session — reuse its slot
  const existing = slots.find(s => s.sessionId === sessionId);
  if (existing) {
    existing.lastUsed = Date.now();
    console.log(`[affinity:${backend.name}] ${sessionId.slice(0, 8)} → slot ${existing.slotId} (reuse)`);
    return existing.slotId;
  }

  // Free slot — exclude ephemeral
  const free = slots.find(s => s.sessionId === null && s.slotId !== ephem);
  if (free) {
    free.sessionId = sessionId;
    free.lastUsed  = Date.now();
    console.log(`[affinity:${backend.name}] ${sessionId.slice(0, 8)} → slot ${free.slotId} (free)`);
    return free.slotId;
  }

  // All slots occupied — evict LRU idle (inFlight === 0), exclude ephemeral
  const idle = slots
    .filter(s => s.inFlight === 0 && s.slotId !== ephem)
    .sort((a, b) => a.lastUsed - b.lastUsed);
  if (idle.length > 0) {
    const victim = idle[0];
    console.log(`[affinity:${backend.name}] ${sessionId.slice(0, 8)} → slot ${victim.slotId} (evicted ${victim.sessionId.slice(0, 8)})`);
    victim.sessionId = sessionId;
    victim.lastUsed  = Date.now();
    return victim.slotId;
  }

  // All slots busy — fall back to unpinned (llama.cpp picks)
  console.log(`[affinity:${backend.name}] ${sessionId.slice(0, 8)} → unassigned (all slots busy)`);
  return -1;
}

function slotStart(backend, slotId) {
  if (slotId >= 0) slotTables[backend.name][slotId].inFlight++;
}
function slotDone(backend, slotId) {
  if (slotId >= 0 && slotTables[backend.name][slotId].inFlight > 0) {
    slotTables[backend.name][slotId].inFlight--;
  }
}

// Detect title-maker / ephemeral requests.
// OpenCode title generator system prompt always starts with this exact phrase.
function isEphemeralRequest(json) {
  if (!json.messages || json.messages.length === 0) return false;
  const sys = json.messages[0];
  if (sys.role !== 'system') return false;
  const content = typeof sys.content === 'string' ? sys.content : '';
  return content.startsWith('You are a title generator');
}

// ---------------------------------------------------------------------------
// Body rewrite: caps max_tokens, applies Qwen3 sampling defaults, sets thinking
// ---------------------------------------------------------------------------
function rewriteBody(bodyStr) {
  if (!bodyStr) return bodyStr;
  try {
    const json = JSON.parse(bodyStr);

    if (json.max_tokens && json.max_tokens > MAX_TOKENS_CAP) {
      console.log(`[proxy] Capping max_tokens: ${json.max_tokens} -> ${MAX_TOKENS_CAP}`);
      json.max_tokens = MAX_TOKENS_CAP;
    }

    // Qwen3 CODING sampling defaults — only fill what client didn't set
    if (json.temperature === undefined || json.temperature === null) json.temperature = QWEN3_DEFAULTS.temperature;
    if (json.top_p === undefined || json.top_p === null)             json.top_p       = QWEN3_DEFAULTS.top_p;
    if (json.top_k === undefined || json.top_k === null)             json.top_k       = QWEN3_DEFAULTS.top_k;
    if (json.presence_penalty === undefined || json.presence_penalty === null) {
      json.presence_penalty = QWEN3_DEFAULTS.presence_penalty;
    }

    // Both backends are llama.cpp Qwen3. preserve_thinking keeps <think>
    // blocks across turns, improving KV cache utilization in agentic sessions.
    if (LLAMACPP_MODELS.has(json.model) && json.chat_template_kwargs === undefined) {
      json.chat_template_kwargs = { enable_thinking: true, preserve_thinking: true };
    }

    return JSON.stringify(json);
  } catch (e) {
    return bodyStr;
  }
}

function isStreamRequest(bodyStr) {
  try { return JSON.parse(bodyStr).stream === true; } catch { return false; }
}

function forwardRequest(clientReq, bodyStr, backend) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    const proxyReq = http.request({
      hostname: backend.host,
      port: backend.port,
      path: clientReq.url,
      method: clientReq.method,
      headers: {
        ...clientReq.headers,
        'content-length': Buffer.byteLength(bodyStr),
        host: `${backend.host}:${backend.port}`,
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

// ---------------------------------------------------------------------------
// Request logging + cost-equivalent injection
// ---------------------------------------------------------------------------
const REQUEST_LOG = process.env.PROXY_REQUEST_LOG || 'C:\\Users\\nickp\\proxy-requests.jsonl';
let reqSeq = 0;

// Anthropic Sonnet 4 pricing for "what would this have cost" comparison
const SONNET_INPUT_PER_M  = 3.00;
const SONNET_OUTPUT_PER_M = 15.00;

function injectCost(responseBody) {
  try {
    const json = JSON.parse(responseBody);
    if (json.usage && json.usage.prompt_tokens != null && json.usage.completion_tokens != null) {
      const inputCost  = (json.usage.prompt_tokens     / 1_000_000) * SONNET_INPUT_PER_M;
      const outputCost = (json.usage.completion_tokens / 1_000_000) * SONNET_OUTPUT_PER_M;
      json.usage.cost_usd        = parseFloat((inputCost + outputCost).toFixed(6));
      json.usage.cost_input_usd  = parseFloat(inputCost.toFixed(6));
      json.usage.cost_output_usd = parseFloat(outputCost.toFixed(6));
      json.usage.cost_model      = 'claude-sonnet-4';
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

// ---------------------------------------------------------------------------
// HTTP server
// ---------------------------------------------------------------------------
const server = http.createServer((clientReq, clientRes) => {
  let body = [];

  clientReq.on('data', chunk => body.push(chunk));
  clientReq.on('end', async () => {
    let bodyStr = Buffer.concat(body).toString();
    let model = null;
    let backend = DEFAULT_BACKEND;
    let slotId = -1;

    if (clientReq.headers['content-type']?.includes('application/json')) {
      bodyStr = rewriteBody(bodyStr);

      try {
        const json = JSON.parse(bodyStr);
        model = json.model;
        backend = getBackend(model);

        const sessionId = clientReq.headers['x-session-affinity'];
        const ephemeral = isEphemeralRequest(json);
        if (sessionId && LLAMACPP_MODELS.has(model)) {
          if (ephemeral) {
            slotId = ephemeralSlot(backend);
            console.log(`[affinity:${backend.name}] ${sessionId.slice(0, 8)} → slot ${slotId} (ephemeral / title-maker)`);
          } else {
            slotId = assignSlot(backend, sessionId);
          }
          if (slotId >= 0) {
            json.id_slot = slotId;
            bodyStr = JSON.stringify(json);
          }
        }
        // Title-makers / ephemeral prompts shouldn't think — the system prompt
        // explicitly demands a tight one-line output. Override thinking off so
        // the small max_tokens budget doesn't get burned in <think> blocks.
        if (ephemeral && LLAMACPP_MODELS.has(model)) {
          json.chat_template_kwargs = { enable_thinking: false };
          bodyStr = JSON.stringify(json);
        }
      } catch {}

      if (clientReq.url.includes('/chat/completions')) logRequestBody(bodyStr, clientReq.headers);
    }

    console.log(`[proxy] ${clientReq.method} ${clientReq.url} model=${model} → ${backend.host}:${backend.port}${slotId >= 0 ? ` slot=${slotId}` : ''}`);

    // Streaming: pipe directly (can't buffer for retry)
    if (isStreamRequest(bodyStr)) {
      slotStart(backend, slotId);
      const proxyReq = http.request({
        hostname: backend.host,
        port: backend.port,
        path: clientReq.url,
        method: clientReq.method,
        headers: {
          ...clientReq.headers,
          'content-length': Buffer.byteLength(bodyStr),
          host: `${backend.host}:${backend.port}`,
        },
      }, (proxyRes) => {
        clientRes.writeHead(proxyRes.statusCode, proxyRes.headers);
        proxyRes.pipe(clientRes, { end: true });
        proxyRes.on('end', () => slotDone(backend, slotId));
      });
      proxyReq.on('error', (err) => {
        slotDone(backend, slotId);
        console.error(`[proxy] Stream error to ${backend.host}:${backend.port}:`, err.message);
        clientRes.writeHead(502);
        clientRes.end('Bad Gateway');
      });
      proxyReq.write(bodyStr);
      proxyReq.end();
      return;
    }

    // Non-streaming: retry on 5xx
    slotStart(backend, slotId);
    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
      try {
        const res = await forwardRequest(clientReq, bodyStr, backend);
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
        slotDone(backend, slotId);
        return;
      } catch (err) {
        if (attempt < MAX_RETRIES) {
          console.error(`[proxy] Attempt ${attempt} error to ${backend.host}:${backend.port}: ${err.message}, retrying...`);
          await new Promise(r => setTimeout(r, RETRY_DELAY_MS));
          continue;
        }
        slotDone(backend, slotId);
        console.error(`[proxy] All retries failed (${backend.host}:${backend.port}):`, err.message);
        clientRes.writeHead(502);
        clientRes.end('Bad Gateway');
        return;
      }
    }
  });
});

// ---------------------------------------------------------------------------
// Prewarm: prefill the per-backend prewarm file's system prompt into each
// backend's non-ephemeral slots on startup. KV survives subsequent requests
// so the first OpenCode turn skips the ~10K-token system-prompt prefill.
//
// PREWARM_BACKEND env var:
//   'local' (default) — prewarm just the local backend
//   'server'          — prewarm just the server backend
//   'both'            — prewarm both
//   'none'            — skip prewarm entirely
//
// Each backend has its own prewarmFile (set in BACKENDS). The file's model
// field is overwritten with the backend's primary model name at warm time.
// ---------------------------------------------------------------------------
const PREWARM_BACKEND_NAME = process.env.PREWARM_BACKEND || 'local';

function primaryModelForBackend(backend) {
  return Object.entries(MODEL_TO_BACKEND).find(([_, be]) => be.name === backend.name)?.[0];
}

async function prewarmBackend(backend) {
  const targetModel = primaryModelForBackend(backend);
  if (!targetModel) {
    console.log(`[prewarm] no model maps to backend ${backend.name}, skipping`);
    return;
  }
  if (!backend.prewarmFile) {
    console.log(`[prewarm] no prewarmFile configured for ${backend.name}, skipping`);
    return;
  }
  let prewarmBody;
  try {
    prewarmBody = JSON.parse(fs.readFileSync(backend.prewarmFile, 'utf8'));
  } catch (e) {
    console.log(`[prewarm] cannot read ${backend.prewarmFile}: ${e.message}, skipping ${backend.name}`);
    return;
  }
  prewarmBody.model = targetModel;
  if (!prewarmBody.chat_template_kwargs) {
    prewarmBody.chat_template_kwargs = { enable_thinking: true, preserve_thinking: true };
  }
  const msgChars = JSON.stringify(prewarmBody.messages).length;
  const ephem = ephemeralSlot(backend);
  console.log(`[prewarm] backend=${backend.name} model=${targetModel} file=${backend.prewarmFile.split('\\').pop()} msg_chars=${msgChars}`);

  for (let i = 0; i < backend.slots; i++) {
    if (i === ephem) {
      console.log(`[prewarm] skipping ${backend.name}/slot ${i} (ephemeral)`);
      continue;
    }
    const body = JSON.stringify({ ...prewarmBody, id_slot: i, max_tokens: 1, stream: false });
    console.log(`[prewarm] warming ${backend.name}/slot ${i}...`);
    const start = Date.now();
    try {
      await new Promise((resolve, reject) => {
        const req = http.request({
          hostname: backend.host,
          port: backend.port,
          path: '/v1/chat/completions',
          method: 'POST',
          headers: { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) },
        }, (res) => {
          let data = '';
          res.on('data', chunk => data += chunk);
          res.on('end', () => {
            const elapsed = ((Date.now() - start) / 1000).toFixed(1);
            console.log(`[prewarm] ${backend.name}/slot ${i} done (${elapsed}s, status ${res.statusCode})`);
            resolve();
          });
        });
        req.on('error', reject);
        req.write(body);
        req.end();
      });
    } catch (err) {
      console.log(`[prewarm] ${backend.name}/slot ${i} failed: ${err.message}`);
    }
  }
  console.log(`[prewarm] backend=${backend.name} all slots warmed`);
}

async function prewarmSlots() {
  if (PREWARM_BACKEND_NAME === 'none') {
    console.log(`[prewarm] disabled (PREWARM_BACKEND=none)`);
    return;
  }
  const targets = PREWARM_BACKEND_NAME === 'both'
    ? Object.values(BACKENDS)
    : [BACKENDS[PREWARM_BACKEND_NAME]].filter(Boolean);
  if (targets.length === 0) {
    console.log(`[prewarm] unknown backend ${PREWARM_BACKEND_NAME}, skipping`);
    return;
  }
  for (const be of targets) await prewarmBackend(be);
}

server.listen(PROXY_PORT, '0.0.0.0', () => {
  console.log(`[proxy] listening on http://0.0.0.0:${PROXY_PORT}`);
  console.log(`[proxy] routes:`);
  for (const [model, be] of Object.entries(MODEL_TO_BACKEND)) {
    console.log(`[proxy]   ${model.padEnd(15)} → ${be.host}:${be.port} (${be.slots} slots, ephem=${ephemeralSlot(be)})`);
  }
  console.log(`[proxy]   <default>       → ${DEFAULT_BACKEND.host}:${DEFAULT_BACKEND.port}`);
  console.log(`[proxy] max_tokens=${MAX_TOKENS_CAP} | retries=${MAX_RETRIES}`);
  console.log(`[proxy] request log: ${REQUEST_LOG}`);
  prewarmSlots().catch(err => console.log(`[prewarm] error: ${err.message}`));
});
