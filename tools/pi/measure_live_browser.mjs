import { execFile, spawn } from 'node:child_process';
import { access, mkdtemp, readFile, realpath, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { promisify } from 'node:util';

const READY_TIMEOUT_MS = 30_000;
const execFileAsync = promisify(execFile);

function dashboardOrigin(value) {
  const url = new URL(value);
  const octets = url.hostname.split('.').map(Number);
  const [first, second] = octets;
  const local = octets.length === 4 && (first === 10 || first === 127
    || (first === 172 && second >= 16 && second <= 31)
    || (first === 192 && second === 168)
    || (first === 169 && second === 254) || (first === 100 && second >= 64 && second <= 127));
  if (!local || url.protocol !== 'http:' || url.username || url.password
      || url.pathname !== '/' || url.search || url.hash || url.origin !== value.replace(/\/$/, '')) {
    throw new Error('Pi 대시보드의 사설 IPv4 HTTP 주소만 사용할 수 있습니다.');
  }
  return url.origin;
}

async function browserExecutable(explicit) {
  if (explicit && (!path.isAbsolute(explicit)
      || !/^(brave|chrome|msedge)\.exe$/i.test(path.basename(explicit)))) {
    throw new Error('Windows Chromium 계열 브라우저의 절대 실행 경로를 지정하세요.');
  }
  const locations = [process.env.PROGRAMFILES, process.env['PROGRAMFILES(X86)'], process.env.LOCALAPPDATA]
    .filter(Boolean);
  const priority = [
    'BraveSoftware/Brave-Browser/Application/brave.exe',
    'Google/Chrome/Application/chrome.exe',
    'Microsoft/Edge/Application/msedge.exe',
  ];
  const paths = explicit ? [explicit] : priority.flatMap(entry => locations.map(dir => path.join(dir, entry)));
  for (const candidate of paths) {
    try {
      await access(candidate);
      return candidate;
    } catch { /* Try the next registered Windows installation. */ }
  }
  throw new Error('Brave, Chrome 또는 Edge 실행 파일을 찾지 못했습니다.');
}

async function poll(probe, timeoutMs, message) {
  const deadline = performance.now() + timeoutMs;
  while (performance.now() < deadline) {
    const result = await probe();
    if (result) return result;
    await delay(200);
  }
  throw new Error(message);
}

async function showMeasurementWindow(pid) {
  if (process.platform !== 'win32' || !Number.isSafeInteger(pid) || pid < 1) return false;
  const script = `
    Add-Type -TypeDefinition @'
    using System;
    using System.Runtime.InteropServices;
    public static class YllMeasurementWindow {
      [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr window);
      [DllImport("user32.dll")] public static extern bool ShowWindowAsync(IntPtr window, int command);
      [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr window, IntPtr order,
        int x, int y, int width, int height, uint flags);
    }
'@
    $handle = [IntPtr]::Zero
    for ($attempt = 0; $attempt -lt 20 -and $handle -eq [IntPtr]::Zero; ++$attempt) {
      $handle = (Get-Process -Id ${pid} -ErrorAction Stop).MainWindowHandle
      if ($handle -eq [IntPtr]::Zero) { Start-Sleep -Milliseconds 100 }
    }
    if ($handle -eq [IntPtr]::Zero) { exit 1 }
    if ([YllMeasurementWindow]::IsIconic($handle)) {
      [void][YllMeasurementWindow]::ShowWindowAsync($handle, 9)
    }
    if (-not [YllMeasurementWindow]::SetWindowPos($handle, [IntPtr](-1), 0, 0, 0, 0, 0x13)) {
      exit 1
    }
  `;
  const exe = path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
  try {
    const encoded = Buffer.from(script, 'utf16le').toString('base64');
    await execFileAsync(exe, ['-NoProfile', '-NonInteractive', '-EncodedCommand', encoded], {
      windowsHide: true, timeout: 8000,
    });
    return true;
  } catch { return false; }
}

async function connectPage(profile, processExit) {
  const endpoint = await poll(async () => {
    if (processExit()) throw new Error('브라우저가 시작 도중 종료되었습니다.');
    let port;
    try {
      [port] = (await readFile(path.join(profile, 'DevToolsActivePort'), 'utf8')).split(/\r?\n/);
      if (!/^\d{1,5}$/.test(port) || Number(port) > 65535 || Number(port) === 0) return null;
      const response = await fetch(`http://127.0.0.1:${port}/json/list`, { redirect: 'error', signal: AbortSignal.timeout(1000) });
      const target = (await response.json()).find(item => item.type === 'page' && item.url === 'about:blank');
      if (!target || !/^[A-F0-9]{32}$/i.test(target.id)) return null;
      return `ws://127.0.0.1:${port}/devtools/page/${target.id}`;
    } catch { return null; }
  }, READY_TIMEOUT_MS, '격리된 브라우저의 디버깅 포트에 연결하지 못했습니다.');

  const socket = new WebSocket(endpoint);
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => { socket.close(); reject(new Error('브라우저 연결 시간 초과')); }, 3000);
    socket.addEventListener('open', () => { clearTimeout(timer); resolve(); }, { once: true });
    socket.addEventListener('error', () => { clearTimeout(timer); reject(new Error('브라우저 연결 실패')); }, { once: true });
  });
  let sequence = 0;
  const pending = new Map();
  socket.addEventListener('message', event => {
    const response = JSON.parse(event.data);
    const request = pending.get(response.id);
    if (!request) return;
    if (response.error) request.reject(new Error('브라우저 디버깅 명령 실패')); else request.resolve(response.result);
  });
  socket.addEventListener('close', () => {
    for (const request of pending.values()) request.reject(new Error('브라우저가 닫혔습니다.'));
  });
  return {
    close: () => socket.close(),
    async call(method, params = {}, timeoutMs = 5000) {
      const id = ++sequence;
      let timer;
      try {
        return await new Promise((resolve, reject) => {
          pending.set(id, { resolve, reject });
          timer = setTimeout(() => reject(new Error('브라우저 명령 시간 초과')), timeoutMs);
          socket.send(JSON.stringify({ id, method, params }));
        });
      } finally {
        clearTimeout(timer);
        pending.delete(id);
      }
    },
  };
}

// Runs in the dashboard document. Collect only status fields and display event timing.
function installProbe(origin) {
  if (location.origin !== origin) throw new Error('대시보드 주소가 변경됐습니다.');
  const rawView = document.querySelector('#camera-wrap');
  const aiButton = document.querySelector('#compare-ai');
  const liveFetch = window.fetch.bind(window);
  let latest;
  let measurement;

  const number = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
  const stamp = value => typeof value === 'string' && /^\d{1,20}$/.test(value) ? value : null;
  const visible = () => document.visibilityState === 'visible';

  function storeStatus(frame, at) {
    if (frame?.available !== true || frame.data_kind !== 'physical_live'
        || typeof frame.session_id !== 'string' || !/^[a-zA-Z0-9._-]{1,80}$/.test(frame.session_id)
        || number(frame.controls?.revision) === null) return;
    const rate = frame.camera?.inference_fps;
    const model = frame.camera?.model_id;
    const status = {
      at,
      session_id: frame.session_id,
      revision: frame.controls.revision,
      ai: frame.controls.ai === true,
      ai_available: frame.controls.ai_available === true,
      camera_on: frame.controls.camera === true,
      lidar_on: frame.controls.lidar === true,
      lidar_receiving: frame.lidar?.stale === false,
      preview_seq: number(frame.preview?.seq),
      preview_stamp_ns: stamp(frame.preview?.stamp_ns),
      preview_fresh: frame.preview?.stale === false,
      analysis_seq: number(frame.camera?.seq),
      camera_width: number(frame.camera?.width),
      camera_height: number(frame.camera?.height),
      model_id: typeof model === 'string' && /^[a-zA-Z0-9._:-]{1,80}$/.test(model) ? model : null,
      detection_ready: frame.camera?.detection_status === 'ready',
      detection_error: frame.camera?.detection_status === 'error',
      semantic_ready: frame.camera?.semantic_status === 'ready',
      semantic_error: frame.camera?.semantic_status === 'error',
      analysis_fresh: frame.camera?.stale === false,
      inference_fps: typeof rate === 'number' && Number.isFinite(rate) && rate >= 0 ? rate : null,
      inference_finished_ns: stamp(frame.camera?.inference_finished_ns),
    };
    if (!latest || at >= latest.at) latest = status;
    if (measurement && at >= measurement.start.at && at <= measurement.deadline) {
      measurement.samples.push(status);
    }
    return status;
  }

  window.fetch = function (input, options) {
    const response = liveFetch(input, options);
    if (input === '/api/live/frame') {
      response.then(reply => {
        const at = performance.now();
        if (reply.ok) reply.clone().json().then(frame => storeStatus(frame, at)).catch(() => {});
      }).catch(() => {});
    }
    return response;
  };

  const observer = new MutationObserver(records => {
    const at = performance.now();
    if (!measurement || at < measurement.start.at || at >= measurement.deadline || !visible()) return;
    for (const record of records) {
      for (const element of record.addedNodes) {
        if (element instanceof HTMLImageElement && element.id === 'camera-image'
            && element.complete && element.naturalWidth > 0) measurement.frames.push(at);
      }
    }
  });
  observer.observe(rawView, { childList: true });
  const markForegroundLoss = () => {
    if (measurement && performance.now() < measurement.deadline && !visible()) measurement.foreground = false;
  };
  document.addEventListener('visibilitychange', markForegroundLoss);

  async function snapshot() {
    const response = await liveFetch('/api/live/frame', {
      cache: 'no-store', mode: 'same-origin', redirect: 'error', signal: AbortSignal.timeout(3000),
    });
    const at = performance.now();
    if (!response.ok) throw new Error('대시보드 상태 응답 실패');
    const sample = storeStatus(await response.json(), at);
    if (!sample) throw new Error('실시간 대시보드 상태를 확인하지 못했습니다.');
    return sample;
  }

  function ready(enabled, requireSemantic) {
    return latest?.ai === enabled && latest.ai_available && latest.camera_on && latest.lidar_on
      && latest.lidar_receiving && latest.preview_fresh && latest.preview_seq !== null
      && performance.now() - latest.at < 1500 && aiButton.matches(':enabled')
      && aiButton.getAttribute('aria-pressed') === String(enabled)
      && (!enabled || (latest.analysis_fresh && latest.detection_ready
        && (!requireSemantic || latest.semantic_ready)));
  }

  window.yllLiveMeasurement = {
    ready,
    initial() {
      return ready(latest?.ai, false) && rawView.querySelector('#camera-image')?.naturalWidth > 0
        && visible() ? { initial_ai: latest.ai } : null;
    },
    toggle(enabled) {
      if (!aiButton.matches(':enabled')) return false;
      if (aiButton.getAttribute('aria-pressed') !== String(enabled)) aiButton.click();
      return true;
    },
    async begin(duration) {
      if (measurement) throw new Error('측정이 이미 진행 중입니다.');
      const start = await snapshot();
      if (!visible()) throw new Error('계측 브라우저 탭이 숨겨졌습니다.');
      if (!start.camera_on || !start.lidar_on || !start.preview_fresh) {
        throw new Error('측정 시작 시 센서 또는 미리보기 상태가 유효하지 않습니다.');
      }
      const deadline = start.at + duration * 1000;
      const finish = new Promise(resolve => setTimeout(async () => {
        try { resolve({ sample: await snapshot() }); } catch { resolve({ sample: null }); }
      }, Math.max(0, deadline - performance.now())));
      measurement = { start, deadline, duration, samples: [start], frames: [], foreground: true, finish };
      return { started: true, duration_s: duration, session_id: start.session_id, control_revision: start.revision };
    },
    async end() {
      if (!measurement) throw new Error('진행 중인 측정이 없습니다.');
      const run = measurement;
      try {
        const { sample: end } = await run.finish;
        const { start, frames, samples, duration } = run;
        if (!end) throw new Error('측정 종료 시 대시보드 상태를 확인하지 못했습니다.');
        samples.push(end);
        samples.sort((left, right) => left.at - right.at);
        if (!samples.every(sample => sample.session_id === start.session_id && sample.revision === start.revision
            && sample.camera_on === true && sample.lidar_on === true && sample.ai === start.ai)) {
          throw new Error('측정 중에 대시보드 세션 또는 센서·AI 설정이 변경됐습니다.');
        }
        if (start.preview_seq === null || end.preview_seq === null || end.preview_seq < start.preview_seq) {
          throw new Error('Pi의 JPEG 생성 순번을 확인하지 못했습니다.');
        }
        const piElapsed = (end.at - start.at) / 1000;
        const jpegFrames = end.preview_seq - start.preview_seq;
        const analysisCount = start.analysis_seq === null || end.analysis_seq === null
          ? null : end.analysis_seq - start.analysis_seq;
        const detectionCoverage = samples.every(sample => sample.detection_ready);
        const semanticReady = start.ai && samples.every(sample => sample.semantic_ready);
        const stableDisplay = run.foreground;
        return {
          elapsed_s: duration,
          browser_frames: frames.length,
          browser_fps: stableDisplay ? frames.length / duration : null,
          foreground: stableDisplay,
          pi_jpeg_frames: jpegFrames,
          pi_jpeg_elapsed_s: piElapsed,
          pi_jpeg_fps: jpegFrames / piElapsed,
          yolo_fps: !start.ai ? 0 : detectionCoverage && analysisCount !== null && analysisCount >= 0
            ? analysisCount / piElapsed : null,
          yolo_fps_basis: start.ai ? 'published_analysis_frame_sequence_delta' : 'ai_control_off',
          semantic_ready: semanticReady,
          session_id: start.session_id,
          control_revision: start.revision,
          preview_seq_start: start.preview_seq,
          preview_seq_end: end.preview_seq,
          analysis_seq_start: start.analysis_seq,
          analysis_seq_end: end.analysis_seq,
          browser_frame_offsets_ms: frames.map(at => at - start.at),
          samples: samples.map(({ at, ...sample }) => ({ offset_ms: at - start.at, ...sample })),
        };
      } finally {
        measurement = null;
      }
    },
    restoreReady(enabled) {
      return latest?.ai === enabled && aiButton.matches(':enabled')
        && aiButton.getAttribute('aria-pressed') === String(enabled);
    },
  };
}

function reply(value) { process.stdout.write(`${JSON.stringify(value)}\n`); }

async function run(origin, executable) {
  const tempRoot = await realpath(tmpdir());
  const profile = await mkdtemp(path.join(tempRoot, 'yll-browser-'));
  let exited = false;
  let child;
  let page;
  let initial;
  let input;
  let cleanupFailed = false;
  const stop = () => input?.close();
  process.once('SIGINT', stop);
  process.once('SIGTERM', stop);

  async function evaluate(expression, timeout = 5000, device = false) {
    const result = await page.call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, timeout);
    if (result.exceptionDetails) {
      if (device) {
        const description = result.exceptionDetails.exception?.description?.split('\n', 1)[0];
        const safe = description?.match(/^Error: ([가-힣A-Za-z0-9 .·-]{1,100})$/);
        throw new Error(safe?.[1] ?? '대시보드에서 측정 명령을 처리하지 못했습니다.');
      }
      return null;
    }
    return result.result.value;
  }

  try {
    child = spawn(executable, [
      '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
      '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-sync',
      '--disable-backgrounding-occluded-windows', '--disable-features=CalculateNativeWinOcclusion',
      '--start-maximized', 'about:blank',
    ], { stdio: 'ignore' });
    child.once('error', () => { exited = true; });
    child.once('exit', () => { exited = true; });
    page = await connectPage(profile, () => exited);
    await page.call('Page.bringToFront');
    const navigation = await page.call('Page.navigate', { url: origin });
    if (navigation.errorText) throw new Error('Pi 대시보드로 이동하지 못했습니다.');
    await poll(() => evaluate(`location.origin === ${JSON.stringify(origin)} && Boolean(document.querySelector('#camera-wrap') && document.querySelector('#compare-ai'))`),
      READY_TIMEOUT_MS, 'Pi 대시보드 UI를 찾지 못했습니다.');
    const windowPinned = await showMeasurementWindow(child.pid);
    await evaluate(`(${installProbe.toString()})(${JSON.stringify(origin)})`, 5000, true);
    initial = await poll(() => evaluate('window.yllLiveMeasurement.initial()'), READY_TIMEOUT_MS,
      '전경 브라우저에서 두 센서가 갱신되고 AI 전환이 가능한지 확인하세요.');
    reply({ ready: true, ...initial, browser: path.basename(executable), window_pinned: windowPinned });
    input = createInterface({ input: process.stdin, crlfDelay: Infinity });
    for await (const line of input) {
      let request;
      try {
        if (line.length > 512) throw new Error('브라우저 측정 명령이 너무 깁니다.');
        request = JSON.parse(line);
        if (!Number.isSafeInteger(request?.id) || request.id < 0) throw new Error('유효한 측정 명령 ID가 필요합니다.');
        const { id, action, enabled, require_semantic: semantic = true, duration_s: seconds = 20 } = request;
        let result;
        switch (action) {
          case 'set-ai':
            if (typeof enabled !== 'boolean' || typeof semantic !== 'boolean') throw new Error('AI 상태를 확인하세요.');
            await showMeasurementWindow(child.pid);
            await page.call('Page.bringToFront');
            await poll(() => evaluate(`window.yllLiveMeasurement.toggle(${enabled})`), 5000, 'AI 전환 버튼을 사용할 수 없습니다.');
            await poll(() => evaluate(`window.yllLiveMeasurement.ready(${enabled}, ${semantic})`), READY_TIMEOUT_MS,
              'AI 전환 후 센서 또는 모델 준비를 확인하지 못했습니다.');
            result = { ai: enabled };
            break;
          case 'begin':
            if (!Number.isInteger(seconds) || seconds < 2 || seconds > 60) throw new Error('브라우저 측정 시간은 2~60초입니다.');
            await page.call('Page.bringToFront');
            result = await evaluate(`window.yllLiveMeasurement.begin(${seconds})`, 6000, true);
            break;
          case 'end':
            result = await evaluate('window.yllLiveMeasurement.end()', 65_000, true);
            break;
          case 'close':
            reply({ id, result: {} });
            return;
          default:
            throw new Error('지원하지 않는 브라우저 측정 명령입니다.');
        }
        reply({ id, result });
      } catch (error) {
        reply({ id: Number.isSafeInteger(request?.id) ? request.id : null, error: error.message });
      }
    }
  } finally {
    input?.close();
    if (initial) {
      const enabled = initial.initial_ai;
      try {
        await poll(() => evaluate(`window.yllLiveMeasurement.toggle(${enabled})`), 5000, 'AI 복원 버튼 시간 초과');
        await poll(() => evaluate(`window.yllLiveMeasurement.restoreReady(${enabled})`), 8000, 'AI 상태 복원 시간 초과');
      } catch {
        process.stderr.write('브라우저 종료 전 초기 AI 상태 복원을 확인하지 못했습니다.\n');
        cleanupFailed = true;
      }
    }
    if (page) {
      await page.call('Browser.close', {}, 1500).catch(() => {});
      page.close();
    }
    if (child && !exited) {
      await delay(400);
      if (!exited) child.kill();
    }
    try {
      const target = await realpath(profile);
      if (path.dirname(target) !== tempRoot || !path.basename(target).startsWith('yll-browser-')) {
        throw new Error('격리 브라우저 프로필 경로 불일치');
      }
      await rm(target, { recursive: true, force: true, maxRetries: 4, retryDelay: 200 });
    } catch {
      process.stderr.write('격리 브라우저 임시 프로필 정리를 확인하지 못했습니다.\n');
      cleanupFailed = true;
    }
    process.removeListener('SIGINT', stop);
    process.removeListener('SIGTERM', stop);
    if (cleanupFailed) process.exitCode = 1;
  }
}

try {
  if (process.argv.length < 3 || process.argv.length > 4 || typeof WebSocket !== 'function') {
    throw new Error('사용법: Node 22+로 measure_live_browser.mjs <Pi HTTP 주소> [Windows 브라우저 경로]');
  }
  await run(dashboardOrigin(process.argv[2]), await browserExecutable(process.argv[3]));
} catch (error) {
  reply({ ready: false, error: error.message });
  process.exitCode = 1;
}
