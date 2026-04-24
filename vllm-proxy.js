// vLLM proxy: caps max_tokens, forces temperature, retries on Harmony errors
const http = require('http');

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
const LLAMACPP_MODELS = new Set(['qwen36-llama', 'qwen36-fate']);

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
      } else {
        json.chat_template_kwargs = { thinking_budget: 512 };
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

const server = http.createServer((clientReq, clientRes) => {
  let body = [];

  clientReq.on('data', chunk => body.push(chunk));
  clientReq.on('end', async () => {
    let bodyStr = Buffer.concat(body).toString();

    if (clientReq.headers['content-type']?.includes('application/json')) {
      bodyStr = rewriteBody(bodyStr);
    }

    let model;
    try { model = JSON.parse(bodyStr).model; } catch {}
    const backendPort = getBackendPort(model);

    // For streaming requests, pipe directly (can't buffer for retry)
    if (isStreamRequest(bodyStr)) {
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
      });
      proxyReq.on('error', (err) => {
        console.error('[proxy] Stream error:', err.message);
        clientRes.writeHead(502);
        clientRes.end('Bad Gateway');
      });
      proxyReq.write(bodyStr);
      proxyReq.end();
      return;
    }

    // Non-streaming: retry on 5xx / Harmony errors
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
        clientRes.writeHead(res.statusCode, res.headers);
        clientRes.end(res.body);
        return;
      } catch (err) {
        if (attempt < MAX_RETRIES) {
          console.error(`[proxy] Attempt ${attempt} error: ${err.message}, retrying...`);
          await new Promise(r => setTimeout(r, RETRY_DELAY_MS));
          continue;
        }
        console.error('[proxy] All retries failed:', err.message);
        clientRes.writeHead(502);
        clientRes.end('Bad Gateway');
        return;
      }
    }
  });
});

server.listen(PROXY_PORT, '0.0.0.0', () => {
  console.log(`[proxy] vLLM proxy listening on http://0.0.0.0:${PROXY_PORT}`);
  console.log(`[proxy] default backend: http://${VLLM_HOST}:${DEFAULT_BACKEND_PORT}`);
  console.log(`[proxy] model routes: ${JSON.stringify(BACKENDS)}`);
  console.log(`[proxy] max_tokens=${MAX_TOKENS_CAP} | retries=${MAX_RETRIES}`);
});
