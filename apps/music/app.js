(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const STORE_KEY = 'cwick.music.v2';
  const TEXT_MODEL_KEY = 'cwick.music.text-model';
  const MUSIC_ID = 'MiniMax-Music3';
  const YUE2_ID = 'YuE2-3B';
  const ACE_ID = 'ACE-Music-V1-Flash';
  const MUSIC_MODEL_KEY = 'cwick.music.model';
  const MAX_AUDIO_BYTES = 32 * 1024 * 1024;
  const QUALITY_TARGET = 99;
  const AUDIO_EXT_MIME = {
    wav: 'audio/wav', mp3: 'audio/mpeg', ogg: 'audio/ogg', oga: 'audio/ogg',
    flac: 'audio/flac', aac: 'audio/aac', m4a: 'audio/mp4', opus: 'audio/opus',
    aif: 'audio/aiff', aiff: 'audio/aiff', webm: 'audio/webm'
  };
  const PHASE_NAMES = {
    load: '加载模型', plan: '音乐规划', tokenize: '提示词', reference_encode: '参考音频编码',
    global_lm: '全局语言模型', depth: 'RVQ 深度解码', condition: '条件编码',
    flow: 'Flow 生成', vocoder: '解码器 / 声码器', wav: 'WAV 封装',
    abc: 'ABC 条件生成', semantic: '语义代码生成', nar: 'NAR 声码器', vae: 'YuE2 VAE 解码', done: '完成'
  };

  const IDEA_THEMES = [
    '雨夜末班车上的短暂相遇', '海边旧车站与未寄出的信', '凌晨便利店里的蓝色灯光',
    '沙漠公路尽头的第一场雪', '旧唱片店顶层的小型演唱会', '月球花园里盛开的电子花',
    '山城清晨雾里的早餐摊', '夏日屋顶上远去的纸飞机', '冬夜厨房里的一碗热汤',
    '废弃剧院重新亮起的舞台灯', '雨后城市屋顶的爵士即兴', '森林深处会发光的溪流',
    '给十年后自己的一段留言', '跨年夜倒计时前的最后一次犹豫', '老电影院散场后的长街',
    '一杯咖啡从热到凉的时间', '远方渔船带回的黎明', '地铁站里错过又重逢的人',
    '凌晨四点仍然亮着的书桌', '风吹过麦田时的故乡', '潜水艇窗外深海的鲸歌',
    '春天第一条解冻的小溪', '在城市天台种下一棵树', '一场只下在回忆里的雪'
  ];
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const byteLength = (value) => encoder.encode(value).length;
  const fitBytes = (value, limit) => {
    const bytes = encoder.encode(value);
    return bytes.length <= limit ? value : decoder.decode(bytes.slice(0, limit)).replace(/\uFFFD+$/, '');
  };

  const S = {
    textModel: '', textLoaded: false, musicLoaded: false, musicModel: MUSIC_ID, musicModels: [],
    textFallback: '', busy: false, pollTimer: 0, pollFailures: 0, taskId: '',
    objectUrl: '', ideaSerial: 0, ideaSeconds: 0,
    sourceAudio: null, audioLoading: false, audioSerial: 0, pendingAudioUrl: '',
    generatedAudio: null, quality: null, reviewPending: false
  };

  function notice(text, bad = true) {
    $('notice').textContent = text || '';
    $('notice').style.color = bad ? 'var(--danger)' : 'var(--accent-2)';
  }

  function clampDuration(value, fallback = 60) {
    const number = Number(value);
    return Math.min(240, Math.max(10, Math.round(Number.isFinite(number) && number > 0 ? number : fallback)));
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  }

  function audioFormat(mime, name) {
    const type = String(mime || '').split(';')[0].trim().toLowerCase();
    const ext = String(name || '').split('.').pop().toLowerCase();
    if (type === 'audio/mpeg' || type === 'audio/mp3' || ext === 'mp3') return 'mp3';
    if (['audio/wav', 'audio/wave', 'audio/x-wav'].includes(type) || ext === 'wav') return 'wav';
    if (type === 'audio/mp4' || ext === 'm4a') return 'm4a';
    if (type === 'audio/ogg' || ['ogg', 'oga'].includes(ext)) return 'ogg';
    if (['flac', 'aac', 'opus', 'aif', 'aiff', 'webm'].includes(ext)) return ext;
    if (type.startsWith('audio/')) {
      const subtype = type.slice(6);
      return /^[a-z0-9]{1,12}$/.test(subtype) ? subtype : '';
    }
    return '';
  }

  function sourceAudioMime(file) {
    const type = String(file.type || '').split(';')[0].trim().toLowerCase();
    if (type.startsWith('audio/')) return type;
    const ext = String(file.name || '').split('.').pop().toLowerCase();
    return AUDIO_EXT_MIME[ext] || '';
  }

  function updateControls() {
    const blocked = S.busy || S.audioLoading;
    $('ideaBtn').disabled = blocked;
    $('submit').disabled = blocked;
    $('switchMusic').disabled = blocked || S.musicLoaded;
    $('audioFile').disabled = blocked;
    $('vocalMode').disabled = blocked;
    $('analyzeAudio').disabled = blocked || !S.sourceAudio;
    $('removeAudio').disabled = blocked || !S.sourceAudio;
    $('qualityBtn').disabled = blocked || !S.sourceAudio
      || !S.quality?.suggestion || !!S.quality?.applied || S.quality.score >= QUALITY_TARGET;
    if ($('musicModel')) $('musicModel').disabled = blocked;
    renderHistory();
  }

  function isVocal() {
    return $('vocalMode').value === 'vocal';
  }

  function defaultSteps(model = S.musicModel) {
    if (model === YUE2_ID) return 32;
    if (model === ACE_ID) return 10;
    return 30;
  }

  function updateMusicDefaults() {
    const steps = $('steps');
    if (steps.dataset.model !== S.musicModel) {
      steps.value = String(defaultSteps());
      steps.dataset.model = S.musicModel;
    }
    $('switchMusic').title = S.musicModel === YUE2_ID
      ? 'YuE2-3B：32 步 ODE，未指定 cfg_scale 时使用原生默认值'
      : (S.musicModel === ACE_ID
        ? 'ACE-Music-V1-Flash：10 步 AB3 Flow（11 次前向/窗口），语言模型生成描述与音乐语义 token'
        : 'MiniMax-Music3：30 步 Flow，cfg_scale=1.7');
  }

  function updateModeUI() {
    const vocal = isVocal();
    $('lyricsField').hidden = !vocal;
    $('submit').textContent = vocal ? '一键生成带人声音乐' : '一键生成纯音乐';
    $('captionHint').textContent = vocal
      ? '英文三段式描述：Global Metadata / Vocal Details / Arrangement。Vocal Details 必须明确主唱音色、语言和演唱方式。'
      : '英文三段式描述：Global Metadata / Vocal Details / Arrangement。纯音乐模式必须明确 Vocals: None。';
    $('ideaHint').textContent = vocal
      ? '文本模型生成英文 Structured Caption 和短歌词；歌词密度随时长自适应。'
      : '文本模型生成英文 Structured Caption，明确无主唱、无歌词、无人声采样。';
  }

  function setAudioHint(text, bad = false) {
    $('audioHint').textContent = text;
    $('audioHint').style.color = bad ? 'var(--danger)' : 'var(--muted)';
  }

  function releaseSourceAudio() {
    if (S.sourceAudio?.url) URL.revokeObjectURL(S.sourceAudio.url);
    S.sourceAudio = null;
  }

  function restoreAudioPreview() {
    const audio = $('audioPreview');
    audio.hidden = !S.sourceAudio;
    $('sourceAudioBox').hidden = !S.sourceAudio;
    if (S.sourceAudio) audio.src = S.sourceAudio.url;
    else {
      audio.removeAttribute('src');
      audio.load();
    }
  }

  function resetQuality() {
    S.quality = null;
    S.generatedAudio = null;
    $('qualityPanel').hidden = true;
    $('qualityStatus').textContent = '等待回评';
    $('qualityStatus').className = 'pill';
    $('qualityScore').textContent = '—';
    $('qualitySummary').textContent = '音乐生成完成后自动回评。';
    $('qualityIssues').replaceChildren();
    const empty = document.createElement('li');
    empty.className = 'muted';
    empty.textContent = '暂无';
    $('qualityIssues').appendChild(empty);
    $('qualitySuggestion').textContent = '暂无';
    $('qualityError').hidden = true;
    $('qualityError').textContent = '';
    updateControls();
  }

  function showQualityPending(text) {
    resetQuality();
    $('qualityPanel').hidden = false;
    $('qualityStatus').textContent = '回评中';
    $('qualityStatus').className = 'pill busy';
    $('qualitySummary').textContent = text;
  }

  function showQualityError(text) {
    $('qualityPanel').hidden = false;
    $('qualityStatus').textContent = '回评失败';
    $('qualityStatus').className = 'pill busy';
    $('qualitySummary').textContent = '音乐已生成并保留播放，但自动回评没有完成。';
    $('qualityError').hidden = false;
    $('qualityError').textContent = text;
    updateControls();
  }

  function renderQuality() {
    if (!S.quality) return;
    $('qualityPanel').hidden = false;
    $('qualityStatus').textContent = S.quality.score >= QUALITY_TARGET
      ? '已达标' : (S.quality.applied ? '已应用建议' : '回评完成');
    $('qualityStatus').className = 'pill ready';
    $('qualityScore').textContent = String(S.quality.score);
    $('qualitySummary').textContent = S.quality.summary;
    $('qualityIssues').replaceChildren();
    if (!S.quality.issues.length) {
      const empty = document.createElement('li');
      empty.className = 'muted';
      empty.textContent = '未发现明显问题';
      $('qualityIssues').appendChild(empty);
    } else {
      for (const issue of S.quality.issues) {
        const li = document.createElement('li');
        li.textContent = issue;
        $('qualityIssues').appendChild(li);
      }
    }
    $('qualitySuggestion').textContent = S.quality.suggestion;
    $('qualityError').hidden = true;
    $('qualityError').textContent = '';
    updateControls();
  }

  function readAudioDuration(url) {
    return new Promise((resolve) => {
      const audio = $('audioPreview');
      const cleanup = () => {
        clearTimeout(timer);
        audio.removeEventListener('loadedmetadata', loaded);
        audio.removeEventListener('error', failed);
      };
      const loaded = () => {
        const duration = audio.duration;
        cleanup();
        resolve(Number.isFinite(duration) && duration > 0 ? duration : null);
      };
      const failed = () => { cleanup(); resolve(null); };
      const timer = setTimeout(() => { cleanup(); resolve(null); }, 15000);
      audio.addEventListener('loadedmetadata', loaded);
      audio.addEventListener('error', failed);
      audio.src = url;
      audio.load();
    });
  }

  async function selectAudio(event) {
    const input = event.currentTarget;
    const files = input.files;
    const file = files?.[0];
    if (!file) return;
    if (files.length > 1) {
      input.value = '';
      setAudioHint('一次只能选择一个参考音频。', true);
      return;
    }
    const serial = ++S.audioSerial;
    input.value = '';
    if (!file.size) {
      setAudioHint('音频文件为空，请重新选择。', true);
      return;
    }
    if (file.size > MAX_AUDIO_BYTES) {
      setAudioHint(`音频超过 32 MiB 上限（当前 ${formatBytes(file.size)}）。`, true);
      return;
    }
    const mime = sourceAudioMime(file);
    const format = audioFormat(mime, file.name);
    if (!mime || !format) {
      setAudioHint('无法识别音频格式，请选择 WAV、MP3、M4A、FLAC 或 OGG 等音频文件。', true);
      return;
    }
    S.audioLoading = true;
    setAudioHint('正在读取音频信息…');
    updateControls();
    const url = URL.createObjectURL(file);
    S.pendingAudioUrl = url;
    try {
      const duration = await readAudioDuration(url);
      if (serial !== S.audioSerial) {
        URL.revokeObjectURL(url);
        if (S.pendingAudioUrl === url) S.pendingAudioUrl = '';
        return;
      }
      releaseSourceAudio();
      S.pendingAudioUrl = '';
      S.sourceAudio = { file, name: file.name || 'reference-audio', size: file.size, mime, format, url, duration };
      $('audioPreview').src = url;
      $('audioPreview').hidden = false;
      $('sourceAudioBox').hidden = false;
      $('audioName').textContent = S.sourceAudio.name;
      $('audioSize').textContent = formatBytes(file.size);
      $('audioDuration').textContent = duration ? `时长 ${duration.toFixed(1)} 秒` : '时长未知';
      const clamped = duration ? clampDuration(duration) : clampDuration($('duration').value);
      $('duration').value = String(clamped);
      const wasClamped = !!duration && (duration < 10 || duration > 240);
      $('audioClampNote').hidden = !wasClamped;
      $('audioClampNote').textContent = wasClamped
        ? `原始时长 ${duration.toFixed(1)} 秒，生成时长已限制为 ${clamped} 秒。`
        : '';
      $('analysisMeta').hidden = true;
      setAudioHint(duration
        ? '参考音频已就绪，可分析生成描述或直接移除。'
        : '参考音频已就绪；无法读取时长，保留当前生成时长。');
      resetQuality();
    } catch (error) {
      URL.revokeObjectURL(url);
      if (S.pendingAudioUrl === url) S.pendingAudioUrl = '';
      if (serial === S.audioSerial) {
        restoreAudioPreview();
        setAudioHint(`读取音频失败：${error.message}`, true);
      }
    } finally {
      if (serial === S.audioSerial) {
        S.audioLoading = false;
        updateControls();
      }
    }
  }

  function removeAudio() {
    S.audioSerial++;
    if (S.pendingAudioUrl) URL.revokeObjectURL(S.pendingAudioUrl);
    S.pendingAudioUrl = '';
    releaseSourceAudio();
    restoreAudioPreview();
    $('audioFile').value = '';
    $('audioName').textContent = '';
    $('audioSize').textContent = '';
    $('audioDuration').textContent = '';
    $('audioClampNote').hidden = true;
    $('audioClampNote').textContent = '';
    $('analysisMeta').hidden = true;
    setAudioHint('选择单个音频后，WeMM 会参考其情绪、音色和节奏，创作全新的纯音乐描述。');
    resetQuality();
    updateControls();
  }

  function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('读取音频数据失败'));
      reader.onabort = () => reject(new Error('读取音频数据已取消'));
      reader.readAsDataURL(blob);
    });
  }

  async function wavObjectiveStats(blob) {
    const buffer = await blob.arrayBuffer();
    const view = new DataView(buffer);
    const tag = (at) => String.fromCharCode(view.getUint8(at), view.getUint8(at + 1),
      view.getUint8(at + 2), view.getUint8(at + 3));
    if (buffer.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null;
    let offset = 12, format = 0, channels = 0, sampleRate = 0, byteRate = 0, bits = 0;
    let dataOffset = -1, dataLength = 0;
    while (offset + 8 <= buffer.byteLength) {
      const id = tag(offset);
      const size = view.getUint32(offset + 4, true);
      if (id === 'fmt ' && offset + 24 <= buffer.byteLength) {
        format = view.getUint16(offset + 8, true);
        channels = view.getUint16(offset + 10, true);
        sampleRate = view.getUint32(offset + 12, true);
        byteRate = view.getUint32(offset + 16, true);
        bits = view.getUint16(offset + 22, true);
      } else if (id === 'data') {
        dataOffset = offset + 8;
        dataLength = Math.min(size, buffer.byteLength - dataOffset);
        break;
      }
      offset += 8 + size + (size & 1);
    }
    if (format !== 1 || (bits !== 16 && bits !== 24) || !channels || !byteRate || dataOffset < 0) return null;
    let peak = 0, clipped = 0;
    const end = dataOffset + dataLength;
    if (bits === 16) {
      for (let at = dataOffset; at + 1 < end; at += 2) {
        const value = Math.abs(view.getInt16(at, true));
        if (value > peak) peak = value;
        if (value >= 32767) clipped++;
      }
    } else {
      for (let at = dataOffset; at + 2 < end; at += 3) {
        let value = view.getUint8(at) | (view.getUint8(at + 1) << 8) | (view.getUint8(at + 2) << 16);
        if (value & 0x800000) value -= 0x1000000;
        value = Math.abs(value);
        if (value > peak) peak = value;
        if (value >= 8388607) clipped++;
      }
    }
    const fullScale = bits === 24 ? 8388608 : 32768;
    return {
      duration: dataLength / byteRate,
      samplePeakDbfs: peak ? 20 * Math.log10(peak / fullScale) : -Infinity,
      clippedSamples: clipped
    };
  }

  async function audioContentPart(audio) {
    if (!audio?.dataUrl) audio.dataUrl = await blobToDataUrl(audio.file);
    return { type: 'input_audio', input_audio: { data: audio.dataUrl, format: audio.format } };
  }

  function parseJsonObject(raw) {
    const text = String(raw || '').trim();
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start < 0 || end <= start) throw new Error('WeMM 没有返回 JSON 对象');
    try {
      return JSON.parse(text.slice(start, end + 1));
    } catch (_) {
      throw new Error('WeMM 返回的 JSON 无法解析');
    }
  }

  function requestChat(content, maxTokens = 2600, temperature = 0.7) {
    return postJson('/v1/chat/completions', {
      model: S.textModel,
      messages: [{ role: 'user', content }],
      max_tokens: maxTokens,
      temperature,
      top_p: 0.95,
      reasoning_effort: 'none',
      stream: false
    });
  }

  function history() {
    try {
      const value = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
      return Array.isArray(value) ? value : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory(items) {
    localStorage.setItem(STORE_KEY, JSON.stringify(items.slice(0, 8)));
    renderHistory();
  }

  function remember(job, idea) {
    const items = history().filter((item) => item.taskId !== job.id);
    items.unshift({
      taskId: job.id,
      title: job.title || idea.title || '',
      prompt: job.style || idea.style || '',
      created: job.created_at || Math.floor(Date.now() / 1000),
      status: job.status || 'queued'
    });
    saveHistory(items);
  }

  function renderHistory() {
    const items = history();
    const list = $('history');
    list.replaceChildren();
    if (!items.length) {
      const li = document.createElement('li');
      li.className = 'muted';
      li.textContent = '暂无历史';
      list.appendChild(li);
      return;
    }
    for (const item of items) {
      const li = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.disabled = S.busy || S.audioLoading;
      button.textContent = item.title || item.prompt || item.taskId;
      button.title = item.prompt || item.taskId;
      button.addEventListener('click', () => openTask(item.taskId));
      const state = document.createElement('span');
      state.className = 'mono muted';
      state.textContent = item.status === 'completed' ? '完成' : item.status;
      li.append(button, state);
      list.appendChild(li);
    }
  }

  async function api(path, options) {
    const response = await fetch(path, options);
    if (response.status === 401) {
      location.href = '/login';
      throw new Error('登录已过期');
    }
    let body = null;
    try { body = await response.json(); } catch (_) {}
    if (!response.ok) {
      const message = body?.msg || body?.error?.message || body?.detail || `HTTP ${response.status}`;
      const error = new Error(message);
      error.status = response.status;
      throw error;
    }
    return body;
  }

  function postJson(path, payload) {
    return api(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
  }

  /* Axis-aesthetic calibration (audio-aes) showed two gaps in the old
   * three-question average: it saturated at 99-100 for both clean and
   * slightly flawed tracks, and it had no question aimed at digital defects
   * (clicks, crackle, dropouts, stuttering). Keep the three positive axes
   * and add an explicit defect question; a segment with audible digital
   * artifacts loses up to 25% of the score even when the positive axes stay
   * high (dropout clips drop from ~79 to ~71 in the probe set). */
  async function systemOneQuality(dataUrl, seconds, stats, instrumental = true) {
    const objective = stats
      ? ` PCM checks: ${stats.duration.toFixed(3)}s, sample peak ${stats.samplePeakDbfs.toFixed(2)} dBFS, clipped samples ${stats.clippedSamples}.`
      : '';
    const questions = {
      clean: {
        type: 'noul',
        instructions: 'Does the attached track sound clean and free of distracting hiss, crackle, static, distortion, or muddiness?',
        criteria: { true: 'Clean and free of distracting artifacts', false: 'Has distracting artifacts' }
      },
      coherent: {
        type: 'noul',
        instructions: instrumental
          ? 'Are the melody, bass, and arrangement clear and coherent rather than obscured by noise?'
          : 'Are the lead vocal, lyrics, melody, bass, and arrangement clear and coherent rather than obscured by noise?',
        criteria: { true: 'Clear and coherent', false: 'Obscured or incoherent' }
      },
      pleasant: {
        type: 'noul',
        instructions: 'Is the overall listening experience clean, comfortable, and pleasant?',
        criteria: { true: 'Pleasant and comfortable', false: 'Unpleasant or uncomfortable' }
      },
      artifacts: {
        type: 'noul',
        instructions: 'Does the attached track contain ANY audible digital artifacts, such as clicks, crackle, stuttering, brief dropouts, glitches, abrupt cut-offs, or hard clipping?',
        criteria: { true: 'One or more audible artifacts', false: 'No audible artifacts' }
      }
    };
    if (!instrumental) questions.vocals = {
      type: 'noul',
      instructions: 'Are audible sung vocals clearly present in the attached track, rather than instrumental music only?',
      criteria: { true: 'Audible sung vocals are present', false: 'No audible sung vocals' }
    };
    const result = await postJson('/v1/systemone', {
      model: S.textModel,
      audios: [dataUrl],
      state: `The attached audio is a ${seconds}-second ${instrumental ? 'instrumental' : 'vocal'} music track.${objective}`,
      questions
    });
    const answers = result.answers || {};
    const values = ['clean', 'coherent', 'pleasant'].map((key) => Number(answers[key]?.noul));
    if (values.some((value) => !Number.isFinite(value))) throw new Error('WeMM System One 未返回完整音质概率');
    const artifactProbability = Number(answers.artifacts?.noul);
    const artifactFree = Number.isFinite(artifactProbability) ? 1 - artifactProbability : 1;
    const axes = values.reduce((sum, value) => sum + value, 0) / values.length;
    const vocalPresence = instrumental ? null : Number(answers.vocals?.noul);
    return {
      score: Math.round((axes * 0.75 + artifactFree * 0.25) * 100),
      probabilities: { clean: values[0], coherent: values[1], pleasant: values[2], artifactFree },
      vocalPresence
    };
  }

  /* Both states come from the live catalog: /v1/models publishes which model
   * the server actually has resident, and a runtime switch can move that flag
   * off index 0. Text entries have no `cwick.kind`; the pipeline models do. */
  async function readModels() {
    try {
      const j = await api('/v1/models', { cache: 'no-store' });
      const data = Array.isArray(j.data) ? j.data : [];
      let loadedText = null;
      let fallbackText = null;
      const music = [];
      for (const entry of data) {
        const c = entry.cwick || {};
        if (!c.kind && c.supported !== false) {
          if (!fallbackText) fallbackText = entry.id;
          if (c.loaded && !loadedText) loadedText = entry;
        }
        if (c.kind === 'music' || entry.id === MUSIC_ID || entry.id === YUE2_ID ||
            entry.id === ACE_ID) music.push(entry);
      }
      S.musicModels = music;
      const savedMusic = localStorage.getItem(MUSIC_MODEL_KEY) || '';
      const availableMusic = music.some((entry) => entry.id === savedMusic) ? savedMusic
        : (music.some((entry) => entry.id === ACE_ID) ? ACE_ID
          : (music.some((entry) => entry.id === YUE2_ID) ? YUE2_ID : MUSIC_ID));
      S.musicModel = music.some((entry) => entry.id === availableMusic) ? availableMusic : MUSIC_ID;
      localStorage.setItem(MUSIC_MODEL_KEY, S.musicModel);
      const selectedMusic = music.find((entry) => entry.id === S.musicModel);
      S.musicLoaded = !!(selectedMusic?.cwick?.loaded);
      const musicSelect = $('musicModel');
      if (musicSelect) {
        const wanted = music.length ? music.map((entry) => entry.id) : [ACE_ID, MUSIC_ID, YUE2_ID];
        if (musicSelect.dataset.ready !== wanted.join(',')) {
          musicSelect.replaceChildren();
          for (const id of wanted) {
            const option = document.createElement('option');
            option.value = id;
            option.textContent = id;
            musicSelect.appendChild(option);
          }
          musicSelect.dataset.ready = wanted.join(',');
        }
        musicSelect.value = S.musicModel;
        musicSelect.disabled = S.busy || S.audioLoading;
      }
      updateMusicDefaults();
      S.textFallback = fallbackText || '';
      S.textLoaded = !!loadedText;
      if (loadedText && loadedText.id) {
        S.textModel = loadedText.id;
        localStorage.setItem(TEXT_MODEL_KEY, loadedText.id);
      } else {
        const saved = localStorage.getItem(TEXT_MODEL_KEY) || '';
        S.textModel = saved && data.some((e) => e.id === saved && !e.cwick?.kind)
          ? saved : (fallbackText || '');
      }
      $('textPill').textContent = S.textLoaded
        ? `文本模型已就绪 · ${S.textModel}` : '文本模型未加载';
      $('textPill').className = `pill${S.textLoaded ? ' ready' : ''}`;
      $('musicPill').textContent = S.musicModel + (S.musicLoaded ? ' · 已就绪' : ' · 按需加载');
      $('musicPill').className = `pill${S.musicLoaded ? ' ready' : ''}`;
      updateControls();
      return true;
    } catch (error) {
      $('textPill').textContent = $('musicPill').textContent = '模型状态不可用';
      notice(error.message);
      return false;
    }
  }

  async function ensureModel(which) {
    await readModels();
    if (which === 'music') {
      if (S.musicLoaded) return;
      await postJson('/v1/models/switch', { model: S.musicModel });
    } else {
      if (S.textLoaded) return;
      if (!S.textModel) throw new Error('目录里没有可用的文本模型');
      await postJson('/v1/models/switch', { model: S.textModel });
    }
    await readModels();
  }

  function setBusy(value) {
    S.busy = value;
    for (const input of document.querySelectorAll('#musicForm input, #musicForm textarea, #musicForm select'))
      input.disabled = value;
    updateControls();
  }

  /* The checkpoint takes a three-section Structured Caption. For pure music,
   * Vocal Details explicitly forbids singers, lyrics and vocal samples. */
  function captionShape(vocal = false) {
    return [
      'Global Metadata',
      'Basic Attributes: bpm is <number>. key is <note>, and scale is <major or minor>. <genre / subgenre>.',
      'Global Emotional Progression: <how the mood moves across the track>.',
      'Application Scenarios & Imagery: <where this music belongs>.',
      'Sonics & Production Profile: <mix, width, low end, dynamics>.',
      'Vocal Details',
      vocal
        ? 'Vocals: <language> <voice type> lead vocal with clear diction, controlled vibrato and natural phrasing.'
        : 'Vocals: None. Pure instrumental; no singer, no lyrics, no sung text, no vocal samples.',
      'Instrumental Focus: <lead instrument, melody, timbre and register>.',
      vocal
        ? 'Vocal FX: <subtle reverb/delay only; no harsh processing or vocal chops>.'
        : 'Vocal FX: None. Do not add vocal chops, harmonies, whispers or processed vocals.',
      'Arrangement',
      'Instrument Lifecycle Description (Primary/Secondary Layering): <primary and secondary instruments and when they enter>.',
      'Groove & Foundation Progression: <drums, percussion, bass>.',
      'Embellishments, Textures & Spatial FX: <short fills, clean textures, space; avoid continuous noise washes>.'
    ].join('\n');
  }

  function captionGuidance(seconds, vocal = false) {
    const short = seconds <= 15;
    const medium = seconds > 15 && seconds <= 60;
    const wordCount = short ? '160-260' : medium ? '220-360' : '250-450';
    const density = short
      ? 'This is a short track. Use one lead voice or instrument plus a minimal bass/percussion foundation. '
        + (vocal ? 'Use only one short vocal phrase and keep the lyrics sparse and easy to sing clearly. ' : '')
        + 'Do not layer rain, wind, crowd, noise beds, vocal chops, or multiple competing melodies. '
        + 'Keep the lead clear and the arrangement sparse enough for a short duration.'
      : medium
        ? 'Use a focused arrangement with one lead instrument and a small supporting ensemble. Avoid dense noise beds and competing melodies.'
        : 'Use a full but coherent arrangement with clear primary and secondary layers.';
    const timeline = short
      ? `Use a simple three-part timeline: 0-2s intro, 2-${Math.max(3, seconds - 2)}s main body, final 2s outro. `
        + 'Keep at least one pitched instrument active until the final 0.5 seconds. No silent gaps, no sudden late re-entry, '
        + 'and no more than three instrument entrances. Keep overall loudness stable; avoid dramatic quiet-loud swings.'
      : 'Arrangement must be a section-by-section timeline with instrument entrances, exits and energy changes.';
    return { wordCount, density, timeline };
  }

  function buildCaptionRequest(topic, seconds, correction = '', vocal = false) {
    const { wordCount, density, timeline } = captionGuidance(seconds, vocal);
    return {
      system: vocal
        ? 'You are a professional songwriter. Output only one valid JSON object with keys title, style, lyrics, yue2_style. '
          + 'Do not wrap it in markdown. yue2_style must be a concise comma-separated English tag string of at most 600 characters. '
          + 'style must be a complete English Structured Caption of ' + wordCount
          + ' English words using exactly these three top-level headings in this order:\n'
          + captionShape(true) + '\n'
          + `The complete vocal track must fit ${seconds} seconds. Write a memorable singable melody and a stable harmony. `
          + 'Vocals must be present: specify language, voice type, diction and phrasing. Keep the lead vocal clear and natural. '
          + 'Avoid noise, distortion, dense effects and aggressive percussion. Never use the words silence or silent. '
          + 'Lyrics must be original, concise and duration-aware: use only as many singable lines as fit clearly '
          + `within ${seconds} seconds. `
          + density + ' ' + timeline
        : 'You are a professional instrumental music producer. Output only an English Structured Caption, '
          + 'with no JSON, no markdown, no bullets, no title, no lyrics, and no commentary. Use exactly these '
          + 'three top-level headings in this order and write ' + wordCount + ' English words:\n'
          + captionShape(false) + '\n'
          + `The complete instrumental track must fit ${seconds} seconds. Keep the stated BPM stable, make the `
          + 'arrangement fit the full duration, and reserve the final section for a clear Outro. '
          + 'Vocals must be None: no singer, no lyrics, no sung text, no vocal samples, no vocal chops, no '
          + 'harmonies, and no whispers. Do not request a lead vocal or an instrumental intro followed by vocals. '
          + 'Describe a memorable instrumental melody, harmonic progression and rhythm section. Keep the lead '
          + 'instrument clear: no continuous white-noise washes, no dense effects that mask the melody, and no '
          + 'unstructured improvisation. Never use the words silence or silent. Keep audible music through the final 0.5 seconds. '
          + density + ' ' + timeline,
      user: `Theme: ${topic}` + (correction ? `\nThe previous response was rejected: ${correction} Return a corrected complete response.` : '')
    };
  }

  function parseIdea(raw) {
    const text = (raw || '').trim();
    if (!text) throw new Error('文本模型没有返回内容');
    const grab = (name) => {
      const marker = `"${name}"`;
      let at = text.indexOf(marker);
      if (at < 0) return '';
      at += marker.length;
      while (/\s/.test(text[at] || '')) at++;
      if (text[at] !== ':') return '';
      at++;
      while (/\s/.test(text[at] || '')) at++;
      if (text[at] !== '"') return '';
      at++;
      let value = '';
      let escaped = false;
      while (at < text.length) {
        const ch = text[at++];
        if (escaped) {
          if (ch === 'n') value += '\n';
          else if (ch === 'r') value += '\r';
          else if (ch === 't') value += '\t';
          else if (ch === 'u' && at + 4 <= text.length) {
            const hex = text.slice(at, at + 4);
            if (/^[0-9a-f]{4}$/i.test(hex)) { value += String.fromCharCode(parseInt(hex, 16)); at += 4; }
          } else value += ch;
          escaped = false;
        } else if (ch === '\\') escaped = true;
        else if (ch === '"') return value;
        else value += ch;
      }
      return '';
    };
    const addSections = (style, source) => {
      let out = style;
      for (const heading of ['Global Metadata', 'Vocal Details', 'Arrangement']) {
        const part = source ? source[heading] : grab(heading);
        if (typeof part === 'string' && part.trim() && !out.includes(heading))
          out += (out ? '\n' : '') + heading + '\n' + part.trim();
      }
      /* WeMM sometimes promotes Vocal Details' field lines to JSON top-level
       * keys instead of keeping them inside the `style` string. Merge them
       * back under their heading so validateCaption sees the required lines. */
      if (source) {
        for (const field of ['Vocals', 'Instrumental Focus', 'Vocal FX']) {
          const value = source[field];
          if (typeof value !== 'string' || !value.trim()) continue;
          if (new RegExp('^' + field + ':', 'im').test(out)) continue;
          const line = field + ': ' + value.trim();
          const at = out.search(/^Vocal Details$/im);
          if (at >= 0) {
            const insertAt = out.indexOf('\n', at) + 1;
            out = out.slice(0, insertAt) + line + '\n' + out.slice(insertAt);
          } else out += (out ? '\n' : '') + line;
        }
      }
      return out;
    };
    let obj = null;
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start >= 0 && end > start) {
      try { obj = JSON.parse(text.slice(start, end + 1)); } catch (_) {}
    }
    if (obj && typeof obj === 'object') {
      let style = typeof obj.style === 'string' ? obj.style : (typeof obj.prompt === 'string' ? obj.prompt : '');
      if (obj.style && typeof obj.style === 'object')
        style = Object.entries(obj.style).map(([key, value]) => key + '\n' + value).join('\n');
      style = addSections(style, obj);
      const title = typeof obj.title === 'string' ? obj.title : '';
      if (!style) throw new Error('文本模型返回的 JSON 里没有描述');
      return { style, title, lyrics: typeof obj.lyrics === 'string' ? obj.lyrics : '',
        yue2_style: typeof obj.yue2_style === 'string' ? obj.yue2_style : '' };
    }
    const style = addSections(grab('style') || grab('prompt'), null);
    if (!style) throw new Error('文本模型没有按 JSON 格式返回描述');
    return { style, title: grab('title'), lyrics: grab('lyrics'), yue2_style: grab('yue2_style') };
  }

  function validateCaption(raw, seconds, vocal = false) {
    let style = (raw || '').trim();
    if (style.startsWith('{')) style = parseIdea(style).style;
    style = style.replace(/```(?:text|json)?/gi, '').replace(/^#{1,6}\s+/gm, '').trim();
    if (!/^Global Metadata$/im.test(style) && /^Basic Attributes:/im.test(style))
      style = 'Global Metadata\n' + style;
    if (!/^Vocal Details$/im.test(style) && /^Vocals:/im.test(style))
      style = style.replace(/^Vocals:/im, 'Vocal Details\nVocals:');
    if (!/^Arrangement$/im.test(style) && /^Instrument Lifecycle Description/im.test(style))
      style = style.replace(/^Instrument Lifecycle Description/im, 'Arrangement\nInstrument Lifecycle Description');
    for (const heading of ['Global Metadata', 'Vocal Details', 'Arrangement']) {
      if (!new RegExp('^' + heading + '$', 'im').test(style))
        throw new Error('描述缺少官方必需段落：' + heading);
    }
    if (vocal) {
      if (/^Vocals:\s*None\b/im.test(style))
        throw new Error('带人声模式不能设置 Vocals: None');
      if (!/^Vocals:\s*(?!None\b).+/im.test(style))
        throw new Error('Vocal Details 必须明确主唱语言、音色和演唱方式');
    } else if (!/^Vocals:\s*None\.?/im.test(style)) {
      throw new Error('纯音乐模式必须明确 Vocals: None');
    }
    if (/\b(silence|silent)\b/i.test(style))
      throw new Error('短曲描述不能要求静音，请保持声音延续到结尾');
    if (!/^Instrumental Focus:/im.test(style))
      throw new Error('Vocal Details 必须明确主要乐器和旋律');
    if (style.length < 900 || byteLength(style) > 4000)
      throw new Error('描述长度不符合官方 Structured Caption 要求（900–4000 字节）');
    const arrangement = style.slice(style.search(/^Arrangement$/im));
    for (const match of arrangement.matchAll(/\b(\d+):(\d{2})\b/g)) {
      if (Number(match[1]) * 60 + Number(match[2]) > seconds)
        throw new Error(`编排时间线超过 ${seconds} 秒，请压缩到请求时长`);
    }
    for (const match of arrangement.matchAll(/\b(\d+)\s*(?:seconds|sec)\b/gi)) {
      if (Number(match[1]) > seconds)
        throw new Error(`编排时间线超过 ${seconds} 秒，请压缩到请求时长`);
    }
    return style;
  }

  function yue2StyleFromCaption(caption, vocal = false) {
    const line = (label) => {
      const match = String(caption || '').match(new RegExp('^' + label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ':\\s*(.+)$', 'im'));
      return match ? match[1].trim() : '';
    };
    const parts = [line('Basic Attributes'), line('Instrumental Focus')];
    const groove = line('Groove & Foundation Progression');
    if (groove) parts.push(groove.split(/(?<=[.!?])\s+/)[0]);
    if (vocal) parts.push(line('Vocals'));
    return parts.filter(Boolean).join(', ').slice(0, 800);
  }

  function yue2VocalAbc(seconds, style = '') {
    const bpmMatch = String(style).match(/\b(\d+(?:\.\d+)?)\s*bpm\b/i);
    const bpm = bpmMatch ? Math.max(40, Math.min(240, Math.round(Number(bpmMatch[1])))) : 120;
    const keyMatch = String(style).match(/key\s+is\s+([A-G](?:-flat|-sharp|#|b)?)[^.]*?scale\s+is\s+(major|minor)/i)
      || String(style).match(/\b([A-G](?:-flat|-sharp|#|b)?)\s+(major|minor)\b/i);
    const rawKey = keyMatch ? keyMatch[1].replace(/-flat$/i, 'b').replace(/-sharp$/i, '#') : 'C';
    const note = rawKey[0].toUpperCase() + rawKey.slice(1).toLowerCase();
    const minor = keyMatch ? keyMatch[2].toLowerCase() === 'minor' : false;
    const bars = Math.max(1, Math.ceil(seconds * bpm / 240));
    const pitchClass = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
    const tonic = pitchClass[note[0]] + (note.includes('#') ? 1 : note.includes('b') ? -1 : 0);
    const intervals = minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
    const names = ['C', '^C', 'D', '_E', 'E', 'F', '^F', 'G', '_A', 'A', '_B', 'B'];
    const degree = (index, bass = false) => {
      const midi = 60 + tonic + intervals[index % 7];
      const name = names[((midi % 12) + 12) % 12];
      return name + (bass ? ',' : '');
    };
    const melody = [0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 4, 3, 1, 2, 0, 1, 2, 3, 4, 0];
    const roots = [0, 0, 3, 3, 4, 4, 0, 0, 5, 5, 3, 3, 4, 4, 0, 0, 4, 4, 3, 4, 0];
    const vocalBars = Array.from({ length: bars }, (_, i) =>
      `${degree(melody[i % melody.length])}2 ${degree(melody[(i + 1) % melody.length])}2`);
    const instrumentalBars = Array.from({ length: bars }, (_, i) =>
      `${degree(roots[i % roots.length], true)}4`);
    return 'X:1\nT:\nM:4/4\nL:1/4\n' + `Q:1/4=${bpm}\n`
      + 'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
      + 'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
      + `K:${note}${minor ? 'min' : 'maj'}\n`
      + 'V: Vocal\n' + vocalBars.join(' | ') + ' |\n'
      + 'V: Ins\n' + instrumentalBars.join(' | ') + ' |\n';
  }

  function validateVocalLyrics(raw, seconds) {
    const lyrics = String(raw || '').trim();
    if (!lyrics) throw new Error('带人声模式需要歌词');
    if (byteLength(lyrics) > 2000) throw new Error('歌词不能超过 2000 字节');
    const text = lyrics.replace(/\[[^\]]*\]/g, ' ').trim();
    const cjk = (text.match(/[\u3400-\u9fff]/g) || []).length;
    const latin = (text.match(/[A-Za-z0-9]+(?:['’][A-Za-z]+)?/g) || []).length;
    const units = cjk + latin;
    const maxUnits = seconds <= 15 ? 36 : seconds <= 60 ? 160 : 600;
    if (!units) throw new Error('歌词不能只有结构标签');
    if (units > maxUnits)
      throw new Error(`歌词密度超过 ${seconds} 秒上限（${units}/${maxUnits}），请缩短`);
    return lyrics;
  }

  async function generateIdea() {
    if (S.busy) return null;
    const serial = ++S.ideaSerial;
    const vocal = isVocal();
    setBusy(true);
    $('taskState').textContent = vocal ? '正在调用文本模型写带人声音乐描述…' : '正在调用文本模型写纯音乐描述…';
    $('phasePill').textContent = '描述生成中';
    notice('');
    try {
      await ensureModel('text');
      const seconds = clampDuration($('duration').value);
      const topic = $('theme').value.trim() || IDEA_THEMES[Math.floor(Math.random() * IDEA_THEMES.length)];
      const title = topic.slice(0, 40);
      $('title').value = fitBytes(title, 80);
      let style = '', lyrics = '', captionError = null;
      for (let attempt = 0; attempt < 2; attempt++) {
        const req = buildCaptionRequest(topic, seconds, captionError ? captionError.message : '', vocal);
        const res = vocal
          ? await requestChat([{ type: 'text', text: req.system + '\n' + req.user }], 2200, 0.7)
          : await postJson('/v1/chat/completions', {
              model: S.textModel,
              messages: [{ role: 'system', content: req.system }, { role: 'user', content: req.user }],
              max_tokens: 2200, temperature: 0.7, top_p: 0.95,
              reasoning_effort: 'none', stream: false
            });
        if (serial !== S.ideaSerial) return null;
        const msg = res.choices?.[0]?.message || {};
        try {
          const idea = vocal ? parseIdea(msg.content || msg.reasoning_content) : { style: msg.content || msg.reasoning_content, title, lyrics: '' };
          style = validateCaption(idea.style, seconds, vocal);
          lyrics = vocal ? validateVocalLyrics(idea.lyrics, seconds) : '';
          if (vocal && idea.title) $('title').value = fitBytes(idea.title, 80);
          break;
        } catch (error) {
          captionError = error;
        }
      }
      if (!style) throw new Error(`文本模型连续两次未返回完整${vocal ? '带人声' : '纯音乐'} Structured Caption：` + captionError.message);
      $('prompt').value = fitBytes(style, 4000);
      $('lyrics').value = lyrics;
      S.yue2Style = yue2StyleFromCaption(style, vocal);
      S.ideaSeconds = seconds;
      $('ideaMeta').hidden = false;
      $('ideaMeta').textContent = `由 ${S.textModel} 生成 · ${seconds} 秒 · ${vocal ? '带人声' : '纯音乐'} · 描述 ${byteLength(style)} 字节`;
      notice('音乐描述已生成，可以直接修改后生成', false);
      $('taskState').textContent = '灵感就绪，点击「一键生成音乐」';
      return { title: $('title').value, style, lyrics };
    } catch (error) {
      if (serial !== S.ideaSerial) return null;
      $('taskState').textContent = '灵感生成失败';
      notice(error.message);
      throw error;
    } finally {
      if (serial === S.ideaSerial) {
        setBusy(false);
        readModels();
      }
    }
  }

  function buildAudioCaptionPrompt(seconds, correction = '', suggestion = '', vocal = false) {
    const { wordCount, density, timeline } = captionGuidance(seconds, vocal);
    const shape = captionShape(vocal);
    if (vocal) {
      return `You are WeMM, analyzing the attached source audio as a professional songwriter. `
        + 'Return ONLY one valid JSON object with exactly the keys "title", "style", "lyrics", and "yue2_style". Do not wrap the JSON in markdown. '
        + 'yue2_style must be one concise comma-separated English tag string of at most 600 characters for a music generator: language, voice, genre, BPM, key, mood, lead instruments, rhythm and production. No headings or lyrics. '
        + 'The title must be a concise, evocative English title. The style must be a complete English Structured Caption of '
        + wordCount + ' English words, using exactly these three top-level headings in this order:\n'
        + shape + '\n'
        + 'Create a new vocal song with a similar mood, timbre, rhythm and vocal character to the source audio. '
        + 'Do not transcribe the source or create a cover performance. Write original, concise English lyrics with short, '
        + 'natural, singable lines; do not paraphrase the source lyrics. '
        + `The complete new vocal track must fit ${seconds} seconds, keep its BPM stable, and reserve a clear Outro. `
        + 'Vocals must be present: specify language, voice type, clear diction, smooth legato phrasing, even breath support '
        + 'and continuous melodic lines; keep the lead vocal clear and intelligible, with no abrupt cut-offs or mechanically '
        + 'segmented phrases. Keep a steady, even pulse throughout with no rhythmic stuttering or sudden dropouts. '
        + 'Avoid noise, distortion, dense effects and aggressive percussion. Never use the words silence or silent. '
        + `Write only as many original, singable lyric lines as fit clearly within ${seconds} seconds; do not pack the arrangement with unnecessary words. `
        + density + ' ' + timeline
        + (suggestion ? `\nApply this quality-review suggestion while preserving the source audio's mood, timbre and rhythm: ${suggestion}` : '')
        + (correction ? `\nThe previous JSON response was rejected: ${correction} Return a corrected complete JSON object.` : '');
    }
    return `You are WeMM, analyzing the attached source audio as a professional instrumental music producer. `
      + 'Return ONLY one valid JSON object with exactly the keys "title", "style", and "yue2_style". Do not wrap the JSON in markdown. '
      + 'yue2_style must be one concise comma-separated English tag string of at most 600 characters for a music generator: genre, BPM, key, mood, lead instruments, rhythm and production. No headings or lyrics. '
      + 'The title must be a concise, evocative English title. The style must be a complete English Structured Caption of '
      + wordCount + ' English words, using exactly these three top-level headings in this order:\n'
      + shape + '\n'
      + 'Create a new pure instrumental with a similar mood, timbre and rhythm to the source audio. '
      + 'Do not transcribe the source, extract stems, reproduce its vocals, or create a cover performance. '
      + `The complete new instrumental track must fit ${seconds} seconds, keep its BPM stable, and reserve a clear Outro. `
      + 'Vocals must be None: no singer, no lyrics, no sung text, no vocal samples, no vocal chops, no harmonies, and no whispers. '
      + 'Describe a memorable instrumental melody, harmonic progression and rhythm section. Keep the lead instrument clear; '
      + 'avoid continuous white-noise washes, dense effects that mask the melody, and unstructured improvisation. '
      + 'Never use the words silence or silent. Keep audible music through the final 0.5 seconds. '
      + density + ' ' + timeline
      + (suggestion ? `\nApply this quality-review suggestion while preserving the source audio's mood, timbre and rhythm: ${suggestion}` : '')
      + (correction ? `\nThe previous JSON caption was rejected: ${correction} Return a corrected complete JSON object.` : '');
  }

  async function generateAudioCaption(audio, seconds, suggestion = '', vocal = false) {
    const audioPart = await audioContentPart(audio);
    let captionError = null;
    for (let attempt = 0; attempt < 2; attempt++) {
      const prompt = buildAudioCaptionPrompt(seconds, captionError ? captionError.message : '', suggestion, vocal);
      const res = await requestChat([{ type: 'text', text: prompt }, audioPart]);
      const msg = res.choices?.[0]?.message || {};
      try {
        const idea = parseIdea(msg.content || msg.reasoning_content);
        idea.style = validateCaption(idea.style, seconds, vocal);
        idea.yue2_style = fitBytes(idea.yue2_style || yue2StyleFromCaption(idea.style, vocal), 800);
        idea.lyrics = vocal ? validateVocalLyrics(idea.lyrics, seconds) : '';
        idea.title = fitBytes(idea.title || audio.name.replace(/\.[^.]+$/, '') || 'Reference Inspiration', 80);
        return idea;
      } catch (error) {
        captionError = error;
      }
    }
    throw new Error(`WeMM 连续两次未返回完整${vocal ? '带人声' : '纯音乐'} Structured Caption：` + captionError.message);
  }

  function applyAudioIdea(idea, seconds, metadata) {
    $('title').value = idea.title;
    $('prompt').value = fitBytes(idea.style, 4000);
    $('lyrics').value = idea.lyrics || '';
    S.yue2Style = idea.yue2_style || yue2StyleFromCaption(idea.style, !$('lyricsField').hidden);
    S.ideaSeconds = seconds;
    $('ideaMeta').hidden = true;
    $('analysisMeta').hidden = false;
    $('analysisMeta').textContent = metadata;
  }

  async function analyzeSourceAudio() {
    if (S.busy || S.audioLoading || !S.sourceAudio) return;
    const serial = ++S.ideaSerial;
    const audio = S.sourceAudio;
    const vocal = isVocal();
    setBusy(true);
    notice('');
    $('taskState').textContent = '正在切换到文本/多模态模型…';
    $('phasePill').textContent = '音频分析中';
    resetQuality();
    try {
      await ensureModel('text');
      const seconds = clampDuration($('duration').value);
      $('taskState').textContent = vocal ? 'WeMM 正在分析参考音频并创作新的带人声作品…' : 'WeMM 正在分析参考音频并创作新纯音乐描述…';
      const idea = await generateAudioCaption(audio, seconds, '', vocal);
      if (serial !== S.ideaSerial) return;
      applyAudioIdea(idea, seconds, `由 ${S.textModel} 分析参考音频 · ${seconds} 秒 · ${vocal ? '带人声' : '纯音乐'} · 描述 ${byteLength(idea.style)} 字节`);
      notice('音频分析完成，标题、描述和歌词已填写，确认后可手动生成', false);
      $('taskState').textContent = '音频描述就绪，点击「一键生成音乐」';
    } catch (error) {
      if (serial !== S.ideaSerial) return;
      $('taskState').textContent = '音频分析失败';
      notice(error.message);
    } finally {
      if (serial === S.ideaSerial) {
        setBusy(false);
        readModels();
      }
    }
  }

  function buildQualityPrompt(job, seconds, stats, instrumental = true) {
    const objective = stats
      ? `Objective PCM checks: duration ${stats.duration.toFixed(3)}s, sample peak ${stats.samplePeakDbfs.toFixed(2)} dBFS, clipped samples ${stats.clippedSamples}.`
      : 'Objective PCM checks are unavailable.';
    return `You are a strict audio QA reviewer. Listen to this ${seconds}-second ${instrumental ? 'instrumental' : 'vocal'} WAV and report only audible technical quality defects. `
      + 'Judge what you actually hear, not any planned arrangement, caption, or title: never report missing instruments, missing sections, '
      + 'or stylistic choices as defects. Quiet passages, breakdowns, fades, and a musical start or ending at the file boundary are musical choices, not defects. '
      + 'Listen actively for: broadband noise or hiss, clicks/crackle/stuttering, brief dropouts or missing audio, abrupt cut-offs inside the track, hard clipping or distortion, '
      + 'band-limited or muffled tone, dynamic pumping, masking or mud. '
      + (instrumental ? '' : 'For vocal tracks also check vocal clarity, lyric intelligibility, tuning, and natural phrasing. ')
      + 'Do not invent defects: report a defect only when it is clearly audible. If none of these defects is audible, issues must be []. '
      + 'Return ONLY one valid JSON object with exactly keys issues, summary, suggestion. '
      + 'issues is an array of concise strings prefixed with category and approximate time, for example "0:42 dropout / stutter" or "1:10 broadband hiss". '
      + 'summary is a short overall assessment, and suggestion is actionable advice for the next generation (or "none" when issues is empty). Do not wrap the JSON in markdown.\n'
      + `Requested duration: ${seconds} seconds. ${objective}`;
  }

  async function reviewGeneratedAudio(job, blob) {
    S.reviewPending = false;
    showQualityPending('音乐已生成，正在切换到文本/多模态模型准备回评…');
    const wavBlob = blob.type === 'audio/wav' ? blob : new Blob([blob], { type: 'audio/wav' });
    S.generatedAudio = {
      file: wavBlob, name: `${job.title || job.id || 'generated'}.wav`,
      mime: 'audio/wav', format: 'wav', size: wavBlob.size, duration: null
    };
    setBusy(true);
    $('taskState').textContent = '音乐已生成，正在切换模型进行 WeMM 音质回评…';
    $('phasePill').textContent = 'WeMM 回评中';
    notice('音乐已生成，正在自动进行 WeMM 音质回评…', false);
    try {
      await ensureModel('text');
      $('taskState').textContent = 'WeMM 正在试听生成结果并给出质量回评…';
      $('qualitySummary').textContent = 'WeMM 正在试听生成结果并给出质量回评…';
      const seconds = clampDuration(job.duration ?? $('duration').value);
      const stats = await wavObjectiveStats(wavBlob);
      const audioPart = await audioContentPart(S.generatedAudio);
      const quality = await systemOneQuality(audioPart.input_audio.data, seconds, stats, job.instrumental !== false);
      let detail = null;
      try {
        const res = await requestChat([
          { type: 'text', text: buildQualityPrompt(job, seconds, stats, job.instrumental !== false) },
          audioPart
        ], 500, 0.0);
        const msg = res.choices?.[0]?.message || {};
        detail = parseJsonObject(msg.content || msg.reasoning_content);
      } catch (_) {}
      const summary = typeof detail?.summary === 'string' && detail.summary.trim()
        ? detail.summary.trim()
        : `System One 概率：干净 ${(quality.probabilities.clean * 100).toFixed(1)}%，连贯 ${(quality.probabilities.coherent * 100).toFixed(1)}%，舒适 ${(quality.probabilities.pleasant * 100).toFixed(1)}%，无数字伪影 ${((quality.probabilities.artifactFree ?? 1) * 100).toFixed(1)}%。`;
      const suggestion = typeof detail?.suggestion === 'string' && detail.suggestion.trim()
        ? detail.suggestion.trim()
        : '优先降低可听见的噪声、裂纹和浑浊，同时保持旋律与低频清晰。';
      const issues = Array.isArray(detail?.issues)
        ? detail.issues.map((issue) => String(issue).trim()).filter(Boolean)
        : (typeof detail?.issues === 'string' && detail.issues.trim() ? [detail.issues.trim()] : []);
      if (quality.vocalPresence !== null && quality.vocalPresence < 0.5)
        issues.unshift('未检测到清晰可听的演唱人声，当前产物可能仍是纯音乐');
      if ((quality.probabilities.artifactFree ?? 1) < 0.9)
        issues.unshift('WeMM 检测到数字伪影风险（咔嗒、掉帧、卡顿或硬削波）');
      if (!issues.length) {
        if (quality.probabilities.clean < 0.9) issues.push('仍有可听见的噪声、裂纹、浑浊或失真风险');
        if (quality.probabilities.coherent < 0.9) issues.push('旋律、低频或编排清晰度不足');
        if (quality.probabilities.pleasant < 0.9) issues.push('整体听感尚未达到干净、舒适的标准');
      }
      S.quality = {
        score: quality.score, issues: issues.slice(0, 12), summary, suggestion, applied: false,
        probabilities: quality.probabilities, vocalPresence: quality.vocalPresence
      };
      const passed = S.quality.score >= QUALITY_TARGET &&
        (S.quality.vocalPresence === null || S.quality.vocalPresence >= 0.5);
      renderQuality();
      notice(passed
        ? `音乐已生成，WeMM 音质回评 ${S.quality.score} 分，已达到 ${QUALITY_TARGET} 分门槛`
        : `音乐已生成，WeMM 音质回评 ${S.quality.score} 分，低于 ${QUALITY_TARGET} 分或人声未通过，可继续按建议迭代`, false);
      $('taskState').textContent = passed
        ? `音乐已生成，WeMM 音质回评达标（${S.quality.score}/${QUALITY_TARGET}）`
        : '音乐已生成，WeMM 音质回评完成，尚未达标';
    } catch (error) {
      showQualityError(error.message);
      notice(`音乐已生成，可播放或下载；WeMM 回评失败：${error.message}`);
      $('taskState').textContent = '音乐已生成，WeMM 回评失败';
      $('phasePill').textContent = '回评失败';
    } finally {
      setBusy(false);
      readModels();
    }
  }

  async function correctCaptionFromReview() {
    if (S.busy || !S.sourceAudio || !S.quality?.suggestion || S.quality.applied
      || S.quality.score >= QUALITY_TARGET) return;
    const serial = ++S.ideaSerial;
    const audio = S.sourceAudio;
    const suggestion = S.quality.suggestion;
    const vocal = isVocal();
    setBusy(true);
    notice('');
    $('qualityStatus').textContent = '修正中';
    $('qualityStatus').className = 'pill busy';
    $('qualityError').hidden = true;
    $('taskState').textContent = '正在结合回评建议和原始音频改写描述…';
    $('phasePill').textContent = '描述修正中';
    try {
      await ensureModel('text');
      const seconds = clampDuration($('duration').value);
      const idea = await generateAudioCaption(audio, seconds, suggestion, vocal);
      if (serial !== S.ideaSerial) return;
      applyAudioIdea(idea, seconds, `按 WeMM 回评修正 · ${S.textModel} · ${seconds} 秒 · ${vocal ? '带人声' : '纯音乐'} · 描述 ${byteLength(idea.style)} 字节`);
      S.quality.applied = true;
      renderQuality();
      notice('已根据回评生成新描述，未自动提交音乐生成；确认后请手动点击生成', false);
      $('taskState').textContent = '修正描述就绪，确认后手动提交音乐生成';
    } catch (error) {
      if (serial !== S.ideaSerial) return;
      $('qualityStatus').textContent = '修正失败';
      $('qualityStatus').className = 'pill busy';
      $('qualityError').hidden = false;
      $('qualityError').textContent = error.message;
      notice(`按回评修正描述失败：${error.message}`);
      $('taskState').textContent = '描述修正失败';
    } finally {
      if (serial === S.ideaSerial) {
        setBusy(false);
        readModels();
      }
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (S.busy) return;
    notice('');
    S.reviewPending = false;
    resetQuality();
    let style = $('prompt').value.trim();
    let submitted = false;
    const vocal = isVocal();
    try {
      if (!style) {
        const idea = await generateIdea();
        if (!idea) return;
        style = $('prompt').value.trim();
      }
      if (!style) throw new Error('请先生成或填写音乐描述');
      const seconds = clampDuration($('duration').value);
      if (S.ideaSeconds && S.ideaSeconds !== seconds)
        throw new Error(`描述按 ${S.ideaSeconds} 秒生成，当前时长为 ${seconds} 秒；请重新生成灵感`);
      style = validateCaption(fitBytes(style, 4000), seconds, vocal);
      const lyrics = vocal
        ? validateVocalLyrics($('lyrics').value, seconds)
        : (seconds <= 15 ? '[Intro]\n[Instrumental]\n[Outro]' : '[Instrumental]');
      const seedText = $('seed').value.trim();
      const seed = seedText ? Number(seedText) : Math.floor(Math.random() * 9007199254740991);
      if (!Number.isSafeInteger(seed) || seed < 0 || seed > 9007199254740991)
        throw new Error('Seed 必须是 0 到 9007199254740991 之间的整数');
      const yue2 = S.musicModel === YUE2_ID;
      const payload = {
        model: S.musicModel,
        customMode: true,
        cot: yue2 ? (vocal ? (seconds > 60 ? 'melody' : 'full') : 'off') : 'full',
        task: 'generate',
        instrumental: !vocal,
        style: yue2 ? (S.yue2Style || yue2StyleFromCaption(style, vocal)) : style,
        title: fitBytes($('title').value.trim() || `灵感 ${new Date().toISOString().slice(0, 10)}`, 80),
        lyrics,
        duration: seconds,
        steps: Math.min(100, Math.max(1, Number($('steps').value) || defaultSteps())),
        seed
      };
      if (yue2 && vocal && seconds <= 60) payload.abc = yue2VocalAbc(seconds, style);
      if (!yue2) payload.cfg_scale = 1.7;
      setBusy(true);
      await ensureModel('music');
      $('taskState').textContent = '正在提交生成任务…';
      $('phasePill').textContent = '提交中';
      const accepted = await postJson('/v1/generate', payload);
      const id = accepted.data?.taskId || accepted.data?.id;
      if (!id) throw new Error('服务端没有返回 taskId');
      submitted = true;
      S.taskId = id;
      S.reviewPending = true;
      remember({ id, ...accepted.data, ...payload }, { title: payload.title, style: payload.style });
      notice('音乐任务已提交，正在实时轮询进度', false);
      openTask(id);
    } catch (error) {
      $('taskState').textContent = '提交失败';
      notice(error.message);
    } finally {
      if (!submitted) setBusy(false);
      readModels();
    }
  }

  function renderJob(job) {
    S.taskId = job.id;
    $('taskState').textContent = `生成任务 · ${job.id}`;
    const percent = Math.round((job.progress || 0) * 100);
    $('phasePill').textContent = `${PHASE_NAMES[job.phase] || job.phase || job.status} ${percent}%`;
    $('phasePill').className = `pill${job.status === 'completed' ? ' ready' : job.status === 'failed' ? ' busy' : ''}`;
    $('progressBar').style.width = `${percent}%`;
    $('progressBar').parentElement.setAttribute('aria-valuenow', String(percent));
    $('progressText').textContent = `${percent}%`;
    $('stepText').textContent = job.steps_total
      ? `${job.backend === 'yue2' ? 'nar' : (job.backend === 'ace' ? 'ace flow' : 'flow')} ${job.steps_done}/${job.steps_total}` : '—';
    $('ideaMeta').hidden = false;
    $('ideaMeta').textContent = `本次请求：${job.instrumental ? '纯音乐' : '带人声'} · 描述 ${byteLength(job.prompt || '')} 字节${job.timing?.prompt_tokens ? ` · prompt ${job.timing.prompt_tokens} tokens` : ''}${job.timing?.ended_early ? ` · 提前 EOS（${job.timing.frames}/${job.timing.requested_frames} 帧）` : ''}`;

    const stages = $('stages');
    stages.replaceChildren();
    for (const stage of job.stage_history || []) {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.textContent = PHASE_NAMES[stage.phase] || stage.phase;
      const value = document.createElement('span');
      value.className = 'stage-time';
      const stagePercent = job.status === 'completed' ? 100 : (stage.total > 0
        ? Math.max(0, Math.min(100, Math.round(stage.done / stage.total * 100)))
        : (stage.phase === job.phase ? percent : 100));
      const amount = stage.duration_ms
        ? `${(stage.duration_ms / 1000).toFixed(2)} s`
        : (stage.total > 0
          ? `${stage.done}/${stage.total}`
          : (['plan', 'global'].includes(stage.phase) ? `${stage.done} tokens` : `${stage.done}`));
      const frameNote = stage.phase === 'depth' && stage.total > 0 ? ` · ${stage.done}/${stage.total} 帧` : '';
      const abcStopped = stage.phase === 'abc' && stage.done < stage.total && job.status !== 'failed';
      value.textContent = abcStopped
        ? `完成 · ${stage.done} tokens · ${amount}`
        : job.status === 'completed' && stage.done < stage.total
          ? `已结束 · ${amount}${frameNote}` : `${stagePercent}% · ${amount}${frameNote}`;
      li.append(name, value);
      li.className = stage.phase === job.phase ? 'active' : 'done';
      stages.appendChild(li);
    }
    if (!(job.stage_history || []).length) {
      const li = document.createElement('li');
      li.className = 'muted';
      li.textContent = job.phase || job.status;
      stages.appendChild(li);
    }

    const timing = $('timing');
    timing.replaceChildren();
    if (job.timing) {
      for (const [key, label] of Object.entries({
        total_ms: '总耗时', load_ms: '加载', tokenize_ms: '分词', reference_encode_ms: '参考编码',
        global_lm_ms: 'Global LM', depth_ms: 'Depth', condition_ms: '条件', flow_ms: 'Flow',
        vocoder_ms: '声码器', wav_ms: 'WAV', abc_ms: 'ABC', semantic_ms: '语义',
        nar_ms: 'NAR', vae_ms: 'VAE'
      })) {
        if (!(key in job.timing)) continue;
        const span = document.createElement('span');
        const name = document.createElement('i');
        name.style.fontStyle = 'normal';
        name.textContent = label;
        const value = document.createElement('b');
        value.textContent = `${(job.timing[key] / 1000).toFixed(2)} s`;
        span.append(name, value);
        timing.appendChild(span);
      }
    } else {
      const span = document.createElement('span');
      span.className = 'muted';
      span.textContent = '完成任务后显示各阶段毫秒数';
      timing.appendChild(span);
    }

    const items = history();
    const current = items.find((item) => item.taskId === job.id);
    if (current && current.status !== job.status) {
      current.status = job.status;
      saveHistory(items);
    }
  }

  async function loadOutput(job) {
    const response = await fetch(job.content_url || `/v1/generate/${job.id}/content`);
    if (response.status === 401) { location.href = '/login'; return; }
    if (!response.ok) throw new Error(`音频下载失败：HTTP ${response.status}`);
    const blob = await response.blob();
    if (S.objectUrl) URL.revokeObjectURL(S.objectUrl);
    S.objectUrl = URL.createObjectURL(blob);
    $('player').src = S.objectUrl;
    $('player').hidden = false;
    $('audioPreview').pause();
    $('player').autoplay = true;
    $('playbackNote').hidden = true;
    $('player').oncanplay = () => {
      $('playbackNote').hidden = true;
      const ready = $('player').play();
      if (ready?.catch) ready.catch(() => { $('playbackNote').hidden = false; });
    };
    const playback = $('player').play();
    if (playback?.catch) playback.catch(() => { $('playbackNote').hidden = false; });
    $('emptyPlayer').hidden = true;
    $('download').href = S.objectUrl;
    $('download').hidden = false;
    $('download').download = `${(job.title || job.id).replace(/[\\/:*?"<>|]/g, '_')}.wav`;
    return blob;
  }

  async function openTask(id) {
    clearTimeout(S.pollTimer);
    S.taskId = id;
    $('taskState').textContent = `正在查询 ${id}…`;
    try {
      const job = await api(`/v1/generate/${encodeURIComponent(id)}`);
      S.pollFailures = 0;
      renderJob(job);
      if (job.status === 'completed') {
        const blob = await loadOutput(job);
        if (S.reviewPending) {
          await reviewGeneratedAudio(job, blob);
        } else {
          setBusy(false);
          readModels();
          notice('音乐已生成，可在线播放或下载 WAV', false);
        }
        return;
      }
      if (job.status === 'failed' || job.status === 'cancelled') {
        setBusy(false);
        readModels();
        notice(job.error?.message || `任务${job.status}`);
        return;
      }
      const slowPhase = ['global_lm', 'depth', 'flow', 'vocoder', 'abc', 'semantic', 'nar', 'vae'].includes(job.phase);
      S.pollTimer = setTimeout(() => openTask(id), slowPhase ? 2000 : 1000);
    } catch (error) {
      if (error.status === 404) {
        setBusy(false);
        readModels();
        notice('任务已不存在（服务重启后内存任务会清空）');
        return;
      }
      S.pollFailures++;
      const delay = Math.min(30000, 1000 * (2 ** Math.min(S.pollFailures - 1, 5)));
      notice(`进度查询失败，${Math.round(delay / 1000)} 秒后重试：${error.message}`);
      S.pollTimer = setTimeout(() => openTask(id), delay);
    }
  }

  $('ideaBtn').addEventListener('click', () => {
    generateIdea().catch(() => {});
  });
  $('musicModel').addEventListener('change', () => {
    S.musicModel = $('musicModel').value;
    localStorage.setItem(MUSIC_MODEL_KEY, S.musicModel);
    S.musicLoaded = !!S.musicModels.find((entry) => entry.id === S.musicModel)?.cwick?.loaded;
    updateMusicDefaults();
    updateControls();
    readModels();
  });
  $('audioFile').addEventListener('change', selectAudio);
  $('vocalMode').addEventListener('change', () => {
    S.ideaSeconds = 0;
    $('title').value = '';
    $('prompt').value = '';
    $('lyrics').value = '';
    $('analysisMeta').hidden = true;
    $('ideaMeta').hidden = true;
    resetQuality();
    updateModeUI();
    notice('已切换音乐模式，请重新生成描述', false);
  });
  $('removeAudio').addEventListener('click', removeAudio);
  $('analyzeAudio').addEventListener('click', () => {
    analyzeSourceAudio().catch(() => {});
  });
  $('qualityBtn').addEventListener('click', () => {
    correctCaptionFromReview().catch(() => {});
  });
  $('musicForm').addEventListener('submit', submit);
  $('switchMusic').addEventListener('click', async () => {
    try {
      setBusy(true);
      await ensureModel('music');
      notice('音乐模型已就绪，可以一键生成', false);
    } catch (error) {
      notice(error.message);
    } finally {
      setBusy(false);
      readModels();
    }
  });
  $('clearHistory').addEventListener('click', () => saveHistory([]));
  function cleanupObjectUrls() {
    if (S.objectUrl) URL.revokeObjectURL(S.objectUrl);
    if (S.sourceAudio?.url) URL.revokeObjectURL(S.sourceAudio.url);
    if (S.pendingAudioUrl) URL.revokeObjectURL(S.pendingAudioUrl);
  }
  window.addEventListener('beforeunload', cleanupObjectUrls);
  window.addEventListener('pagehide', cleanupObjectUrls);

  setBusy(false);
  updateModeUI();
  resetQuality();
  readModels();
})();
