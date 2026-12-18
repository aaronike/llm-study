/*!
 * runtime.js — environment-adaptive runtime for the vLLM console.
 *
 * The pages under docs/ are self-contained and call the live console APIs
 * with absolute paths (/study/api/..., /api/..., /v1/...).  This file makes the
 * same pages work when they are served from a plain static file server:
 *
 *   1. probe   — request ./api/health and ./study/api/metrics (same origin,
 *                1.5 s timeout).  Any successful JSON response => "live",
 *                otherwise => "static".
 *   2. live    — page behaviour is untouched; every fetch is forwarded.
 *   3. static  — window.fetch is wrapped so that the known API paths are served
 *                from data/*.json; unknown API paths return 404 JSON and write
 *                requests (POST/PUT/DELETE) return 503 JSON so the pages can
 *                show their existing degradation hints.  Navigation links are
 *                rewritten to the flat *.html files as well.
 *
 * It also mounts a small environment badge (top-right, inside the nav bar):
 * "● 实时" for live mode and "◐ 静态快照" for static mode.
 *
 * No dependencies, no CDN, no build step.
 */
(function () {
  'use strict';

  var PROBE_TIMEOUT = 1500;              /* ms, per probe */
  /* Same-origin probes.  The `./` variants are the canonical form; the
     root-absolute variants are required because live pages are served at
     nested routes (/study/model, ...), where `./api/health` would resolve to
     /study/api/health.  Static hosting fails all of them quickly. */
  var PROBES = ['./api/health', './study/api/metrics', '/api/health', '/study/api/metrics'];

  /* absolute API path -> static snapshot file (relative to the document) */
  var API_MAP = {
    '/study/api/metrics': 'data/metrics.json',
    '/study/api/model': 'data/model.json',
    '/study/api/models': 'data/models.json',
    '/v1/models': 'data/v1-models.json',
    '/api/health': 'data/health.json',
    '/api/models': 'data/model-presets.json',
    '/api/overview': 'data/overview.json',
    '/api/runs': 'data/runs.json',
    '/api/benchmarks': 'data/benchmarks.json',
    '/api/tasks': 'data/tasks.json'
  };

  /* flat page files, used in static mode so the nav keeps working under any
     deployment sub-path (e.g. GitHub Pages /<repo>/) */
  var PAGE_MAP = {
    '/study': 'study.html',
    '/study/model': 'model.html',
    '/study/model-multi': 'model.html',
    '/study/models': 'models.html',
    '/study/systemone': 'systemone.html',
    '/study/arch': 'arch.html',
    '/study/tuning': 'tuning.html',
    '/study/kvcache': 'kvcache.html',
    '/study/quant': 'quant.html',
    '/study/pd': 'pd.html',
    '/study/strata': 'strata.html',
    '/study/eval': 'eval.html'
  };

  var API_RE = /^\/(?:study\/api|api|v1)(?:\/|$)/;
  var nativeFetch = (typeof window.fetch === 'function') ? window.fetch.bind(window) : null;

  var env = {
    mode: 'probing',       /* 'probing' | 'live' | 'static' */
    live: false,
    static: false,
    ready: false,
    probe: {},
    startedAt: Date.now()
  };
  window.LLM_ENV = env;

  var pending = [];        /* API fetches waiting for the probe to settle */
  var settled = false;

  /* ------------------------------------------------------------------ */
  /* diagnostics (opt-in, only when ?__probe=1 is present)               */
  /* ------------------------------------------------------------------ */
  var probeErrors = [];
  var collectDiagnostics = /[?&]__probe=1(?:&|$)/.test(location.search);
  if (collectDiagnostics) {
    window.__LLM_PROBE = { mode: 'probing', errors: probeErrors, probe: env.probe };
    window.addEventListener('error', function (e) {
      var msg = e && e.message ? e.message : 'resource error';
      probeErrors.push('error: ' + msg + (e && e.filename ? ' @' + e.filename : ''));
    }, true);
    window.addEventListener('unhandledrejection', function (e) {
      var r = e && e.reason;
      probeErrors.push('unhandledrejection: ' + ((r && (r.message || r)) || 'unknown'));
    });
    var origConsoleError = console.error;
    console.error = function () {
      try {
        probeErrors.push('console.error: ' + Array.prototype.map.call(arguments, function (x) {
          return String(x && x.message ? x.message : x);
        }).join(' '));
      } catch (ignored) { /* never break the page because of diagnostics */ }
      return origConsoleError.apply(console, arguments);
    };
  }

  /* ------------------------------------------------------------------ */
  /* helpers                                                            */
  /* ------------------------------------------------------------------ */
  function now() {
    return (window.performance && performance.now) ? performance.now() : Date.now();
  }

  function pathOf(input) {
    var raw = (typeof input === 'string') ? input
            : (input && typeof input.url === 'string') ? input.url : '';
    if (!raw) return '/';
    try {
      return new URL(raw, document.baseURI).pathname || '/';
    } catch (e) {
      return raw.split('?')[0].split('#')[0] || '/';
    }
  }

  function cleanPath(path) {
    if (!path) return '/';
    var p = path.split('?')[0].split('#')[0];
    if (p.length > 1) p = p.replace(/\/+$/, '');
    return p || '/';
  }

  function methodOf(input, init) {
    var m = (init && init.method) || (input && input.method) || 'GET';
    return String(m).toUpperCase();
  }

  function isApiPath(path) {
    return API_RE.test(cleanPath(path));
  }

  function jsonResponse(payload, status) {
    return new Response(JSON.stringify(payload), {
      status: status,
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
        'X-LLM-ENV': env.mode
      }
    });
  }

  function fetchWithTimeout(url, ms) {
    var options = { cache: 'no-store', credentials: 'same-origin' };
    var controller = null;
    if (typeof AbortController === 'function') {
      controller = new AbortController();
      options.signal = controller.signal;
    }
    var timer = setTimeout(function () {
      if (controller) { try { controller.abort(); } catch (e) {} }
    }, ms);
    return nativeFetch(url, options).then(function (r) {
      clearTimeout(timer);
      return r;
    }, function (e) {
      clearTimeout(timer);
      throw e;
    });
  }

  /* ------------------------------------------------------------------ */
  /* static-mode response                                               */
  /* ------------------------------------------------------------------ */
  function staticResponse(path, method, api) {
    if (method !== 'GET' && method !== 'HEAD') {
      return Promise.resolve(jsonResponse({
        detail: '静态快照模式：写操作（压测 / 发起评测 / 对话 / tokenize）不可用；数据来自 docs/data/*.json',
        mode: 'static',
        path: path
      }, 503));
    }
    if (!api) {
      return Promise.resolve(jsonResponse({
        error: 'static snapshot: endpoint unavailable',
        mode: 'static',
        path: path
      }, 404));
    }
    var target = API_MAP[path];
    if (!target) {
      return Promise.resolve(jsonResponse({
        error: 'static snapshot: endpoint unavailable',
        mode: 'static',
        path: path
      }, 404));
    }
    return nativeFetch(target, { cache: 'no-store' }).then(function (r) {
      if (r.ok) return r;
      return jsonResponse({
        error: 'static snapshot missing',
        mode: 'static',
        path: path,
        file: target
      }, 404);
    }, function (e) {
      return jsonResponse({
        error: 'static snapshot fetch failed',
        mode: 'static',
        path: path,
        file: target,
        detail: String((e && e.message) || e)
      }, 404);
    });
  }

  function dispatch(input, init, path, method, api) {
    if (env.mode === 'static') return staticResponse(path, method, api);
    return nativeFetch(input, init);
  }

  /* ------------------------------------------------------------------ */
  /* fetch interceptor                                                  */
  /* ------------------------------------------------------------------ */
  function installFetchInterceptor() {
    if (!nativeFetch) return;
    window.fetch = function (input, init) {
      var path = cleanPath(pathOf(input));
      var method = methodOf(input, init);
      var write = (method !== 'GET' && method !== 'HEAD');
      var api = isApiPath(path);
      /* page assets / snapshot files: never touched */
      if (!api && !write) return nativeFetch(input, init);
      /* cross-origin writes are not ours to block */
      if (write && !api && !isSameOrigin(input)) return nativeFetch(input, init);
      if (!settled) {
        return new Promise(function (resolve, reject) {
          pending.push({
            input: input, init: init, path: path, method: method, api: api,
            resolve: resolve, reject: reject
          });
        });
      }
      return dispatch(input, init, path, method, api);
    };
  }

  /* ------------------------------------------------------------------ */
  /* environment probe                                                  */
  /* ------------------------------------------------------------------ */
  function isSameOrigin(input) {
    var raw = (typeof input === 'string') ? input
            : (input && typeof input.url === 'string') ? input.url : '';
    if (!raw) return true;
    try {
      return new URL(raw, document.baseURI).origin === location.origin;
    } catch (e) {
      return true;
    }
  }

  function probeApi(url) {
    var t0 = now();
    return fetchWithTimeout(url, PROBE_TIMEOUT).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.text().then(function (body) {
        JSON.parse(body);        /* must be a JSON endpoint */
        return { url: url, ok: true, status: r.status, ms: Math.round(now() - t0) };
      });
    });
  }

  /* Primary probe: the gateway serves docs/data/health.json with the response
     header `X-LLM-Env: live`; a plain static server serves the same file
     without it.  Both answers are HTTP 200, so probing in static mode does not
     emit spurious "Failed to load resource" 404 entries in the console.  The
     documented ./api/health + ./study/api/metrics probes are kept as a
     fallback for setups where the snapshot file is not available. */
  function probeSnapshot() {
    var t0 = now();
    return fetchWithTimeout('data/health.json', PROBE_TIMEOUT).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json().then(function () {
        var servedBy = r.headers.get('x-llm-env') || 'static';
        return {
          url: 'data/health.json', ok: true, status: r.status,
          servedBy: servedBy,
          live: String(servedBy).toLowerCase() === 'live',
          ms: Math.round(now() - t0)
        };
      });
    });
  }

  function detect() {
    return new Promise(function (resolve) {
      var done = false;
      var hard = setTimeout(function () { finish('static', 'timeout'); }, PROBE_TIMEOUT + 250);

      function finish(mode, source) {
        if (done) return;
        done = true;
        settled = true;
        clearTimeout(hard);
        env.detectedBy = source;
        resolve(mode);
      }

      function fallbackApiProbes() {
        var settledProbe = false;
        var remaining = PROBES.length;
        PROBES.forEach(function (url) {
          probeApi(url).then(function (info) {
            env.probe[url] = info;
            remaining -= 1;
            if (!settledProbe) { settledProbe = true; finish('live', 'api-probe'); }
          }, function (err) {
            env.probe[url] = {
              url: url, ok: false,
              error: String((err && err.message) || err || 'failed')
            };
            remaining -= 1;
            if (!settledProbe && remaining === 0) {
              settledProbe = true;
              finish('static', 'api-probe');
            }
          });
        });
      }

      probeSnapshot().then(function (info) {
        env.probe['data/health.json'] = info;
        finish(info.live ? 'live' : 'static',
               info.live ? 'snapshot-header' : 'static-file');
      }, function (err) {
        env.probe['data/health.json'] = {
          url: 'data/health.json', ok: false,
          error: String((err && err.message) || err || 'failed')
        };
        fallbackApiProbes();
      });
    });
  }

  /* ------------------------------------------------------------------ */
  /* badge / static navigation                                          */
  /* ------------------------------------------------------------------ */
  function injectStyle() {
    if (document.getElementById('llm-env-style')) return;
    var style = document.createElement('style');
    style.id = 'llm-env-style';
    style.textContent = [
      '.llm-env-badge{display:inline-flex;align-items:center;gap:4px;',
      'margin-left:10px;padding:2px 9px;border-radius:999px;',
      'font:11px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;',
      'letter-spacing:.02em;white-space:nowrap;user-select:none;cursor:default;',
      'border:1px solid rgba(46,204,113,.45);color:#7ee2a8;background:rgba(46,204,113,.08)}',
      '.llm-env-badge.static{border-color:rgba(240,180,41,.5);color:#f0b429;',
      'background:rgba(240,180,41,.08)}',
      '.llm-env-badge.probing{border-color:#39414f;color:#8b93a3;background:rgba(139,147,163,.08)}',
      '.llm-env-badge b{font-weight:600;letter-spacing:.03em}'
    ].join('');
    (document.head || document.documentElement).appendChild(style);
  }

  function mountBadge() {
    if (document.getElementById('llm-env-badge')) return;
    injectStyle();
    var badge = document.createElement('span');
    badge.id = 'llm-env-badge';
    badge.className = 'llm-env-badge ' + (env.mode === 'probing' ? 'probing' : env.mode);
    badge.textContent = env.mode === 'live' ? '● 实时' :
                        env.mode === 'static' ? '◐ 静态快照' : '… 探测中';
    badge.title = env.mode === 'live'
      ? '实时模式：页面通过同源 API 读取本机 vLLM 网关 / 评测后端'
      : env.mode === 'static'
        ? '静态快照模式：数据来自 docs/data/*.json（' +
          'metrics/model/models/overview/runs/benchmarks/tasks 等），写操作不可用'
        : '正在探测同源 API…';
    var nav = document.querySelector('nav.tabs') || document.querySelector('nav');
    if (nav) {
      nav.appendChild(badge);
    } else {
      badge.style.position = 'fixed';
      badge.style.right = '14px';
      badge.style.bottom = '14px';
      badge.style.zIndex = '9999';
      document.body.appendChild(badge);
    }
  }

  function updateBadge() {
    var badge = document.getElementById('llm-env-badge');
    if (!badge) { mountBadge(); return; }
    badge.className = 'llm-env-badge ' + env.mode;
    badge.textContent = env.mode === 'live' ? '● 实时' : '◐ 静态快照';
    badge.title = env.mode === 'live'
      ? '实时模式：页面通过同源 API 读取本机 vLLM 网关 / 评测后端'
      : '静态快照模式：数据来自 docs/data/*.json，写操作不可用';
  }

  /* Elements marked data-live-only need the local backend (部署管理、API 文档、
     模型启停/指标链接……).  The public static site is built without them, so the
     static mode removes them from the DOM and re-counts the entry cards. */
  function applyLiveOnlyFilter() {
    var nodes = document.querySelectorAll('[data-live-only]');
    Array.prototype.forEach.call(nodes, function (el) {
      if (el.parentNode) el.parentNode.removeChild(el);
    });
    var count = document.getElementById('entry-count');
    if (count) {
      var n = document.querySelectorAll('.entries .entry').length;
      count.textContent = n + ' 个入口';
    }
  }

  function rewriteNavLinks() {
    /* the deployment page itself is not published on the static site */
    var liveOnlyLinks = document.querySelectorAll(
      'a[href="/study/deploy"], a[href="/study/deploy#"], a[href="deploy.html"]');
    Array.prototype.forEach.call(liveOnlyLinks, function (a) {
      if (a.parentNode) a.parentNode.removeChild(a);
    });
    var links = document.querySelectorAll('a[href]');
    Array.prototype.forEach.call(links, function (a) {
      var raw = a.getAttribute('href') || '';
      if (!raw || raw.charAt(0) === '#') return;
      var hash = '';
      var hashAt = raw.indexOf('#');
      if (hashAt >= 0) { hash = raw.slice(hashAt); raw = raw.slice(0, hashAt); }
      var path = cleanPath(pathOf(raw));
      var page = PAGE_MAP[path];
      if (page) a.setAttribute('href', page + hash);
    });
    /* the FastAPI /docs link has no static counterpart */
    var apiLink = document.querySelector('nav.tabs a[href="/docs"]');
    if (apiLink && apiLink.parentNode) apiLink.parentNode.removeChild(apiLink);
  }

  function ensureFavicon() {
    if (document.querySelector('link[rel~="icon"]')) return;
    var link = document.createElement('link');
    link.rel = 'icon';
    link.href = 'data:,';
    (document.head || document.documentElement).appendChild(link);
  }

  function onDomReady(fn) {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', fn, { once: true });
    } else {
      fn();
    }
  }

  /* 静态模式下从 data/models.json 的 _snapshot 读取快照时间：
     更新右上角 badge，并在页面 <footer> 追加一行快照时间。无元数据时保持原样。 */
  function showSnapshotMeta() {
    if (!nativeFetch) return;
    nativeFetch('data/models.json', { cache: 'no-store' })
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(function (d) {
        var s = d && d._snapshot;
        if (!s || !s.at) return;
        var at = String(s.at).replace('T', ' ').replace(/([+-]\d\d:\d\d|Z)$/, '');
        var vv = '';
        try {
          var v = s.vllm || {};
          if (v.default) vv += ' · 默认实例 vLLM ' + v.default;
          if (v.main_env) vv += ' · 主环境 vLLM ' + v.main_env;
        } catch (e) { /* ignore */ }
        var badge = document.getElementById('llm-env-badge');
        if (badge) {
          badge.textContent = '◐ 静态快照 · ' + at;
          badge.title = '静态快照模式：数据来自 docs/data/*.json；快照时间 ' + s.at + vv +
            ' · 来源 ' + (s.source || 'docs/data') + '；写操作不可用';
        }
        var foots = document.querySelectorAll('footer');
        Array.prototype.forEach.call(foots, function (f) {
          if (f.querySelector('.llm-snap')) return;
          var sp = document.createElement('span');
          sp.className = 'llm-snap';
          sp.textContent = '静态快照 ' + at;
          f.appendChild(sp);
        });
      })
      .catch(function () { /* 无元数据时保持原样 */ });
  }

  function mountStaticChrome() {
    onDomReady(function () {
      ensureFavicon();
      injectStyle();
      mountBadge();
      if (env.mode === 'static') { applyLiveOnlyFilter(); rewriteNavLinks(); showSnapshotMeta(); }
    });
  }

  /* ------------------------------------------------------------------ */
  /* diagnostics report (hidden; only for automated acceptance checks)  */
  /* ------------------------------------------------------------------ */
  function scheduleDiagnostics() {
    if (!collectDiagnostics) return;
    var write = function () {
      var host = document.body || document.documentElement;
      var el = document.getElementById('llm-probe-report');
      if (!el) {
        el = document.createElement('div');
        el.id = 'llm-probe-report';
        el.style.display = 'none';
        host.appendChild(el);
      }
      window.__LLM_PROBE.mode = env.mode;
      window.__LLM_PROBE.probe = env.probe;
      el.textContent = 'LLM_PROBE ' + JSON.stringify({
        mode: env.mode,
        errors: probeErrors.slice(0, 25),
        probe: env.probe
      });
    };
    setTimeout(write, 2500);
    setTimeout(write, 6000);
  }

  /* ------------------------------------------------------------------ */
  /* boot                                                               */
  /* ------------------------------------------------------------------ */
  if (!nativeFetch) {
    env.mode = 'static';
    env.static = true;
    env.ready = true;
    mountedFallback();
    return;
  }

  function mountedFallback() {
    onDomReady(function () {
      ensureFavicon();
      injectStyle();
      mountBadge();
    });
  }

  installFetchInterceptor();
  scheduleDiagnostics();

  detect().then(function (mode) {
    env.mode = mode;
    env.live = (mode === 'live');
    env.static = (mode === 'static');
    env.ready = true;
    env.detectedAt = Date.now();

    /* release every fetch the pages issued while probing */
    var waiting = pending;
    pending = [];
    waiting.forEach(function (item) {
      try {
        item.resolve(dispatch(item.input, item.init, item.path, item.method, item.api));
      } catch (e) {
        item.reject(e);
      }
    });

    mountStaticChrome();
  });
})();
