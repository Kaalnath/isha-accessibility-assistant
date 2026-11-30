// Speech to captions using the browser Web Speech API (SpeechRecognition).
// Support varies by browser and the recognition service is browser-managed; Chrome/Edge
// typically stream audio to an online service, so internet access is usually required.

const FATAL = new Set(['not-allowed', 'service-not-allowed', 'audio-capture', 'language-not-supported', 'network']);

export function describeSpeechError(code) {
  switch (code) {
    case 'not-allowed':
      return 'Microphone permission was denied. Allow microphone access for this site in your browser settings, then choose Start listening again.';
    case 'service-not-allowed':
      return 'The browser blocked its speech recognition service for this page. Check your browser privacy settings.';
    case 'audio-capture':
      return 'No working microphone was found. Connect a microphone and try again.';
    case 'network':
      return 'The browser’s speech recognition service could not be reached. This feature needs an internet connection in most browsers.';
    case 'language-not-supported':
      return 'This browser does not support recognition for the selected language. Choose another language.';
    case 'no-speech':
      return 'No speech was heard yet.';
    default:
      return `Speech recognition stopped unexpectedly (${code}).`;
  }
}

export function createCaptioner({ Ctor, onInterim, onFinal, onState, onError }) {
  let rec = null;
  let wanted = false;
  let lang = 'en-US';
  let restarts = [];

  function build() {
    rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    rec.lang = lang;
    rec.onstart = () => onState('listening');
    rec.onresult = (e) => {
      let interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const result = e.results[i];
        const text = result[0].transcript;
        if (result.isFinal) onFinal(text.trim());
        else interim += text;
      }
      onInterim(interim.trim());
    };
    rec.onerror = (e) => {
      if (FATAL.has(e.error)) {
        wanted = false;
        onError(e.error, describeSpeechError(e.error));
      } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
        onError(e.error, describeSpeechError(e.error));
      }
    };
    rec.onend = () => {
      onInterim('');
      if (!wanted) { onState('idle'); return; }
      // Browsers end recognition after silence; restart, but stop if it keeps failing fast.
      const now = Date.now();
      restarts = restarts.filter((t) => now - t < 5000);
      restarts.push(now);
      if (restarts.length > 5) {
        wanted = false;
        onState('idle');
        onError('restart-loop', 'Speech recognition keeps stopping. Check your microphone and connection, then try again.');
        return;
      }
      setTimeout(() => { if (wanted) { try { rec.start(); } catch { /* already started */ } } }, 250);
    };
  }

  return {
    start(newLang) {
      lang = newLang || lang;
      wanted = true;
      restarts = [];
      build();
      onState('starting');
      try { rec.start(); } catch (err) { wanted = false; onState('idle'); onError('start-failed', `Could not start listening: ${err.message}`); }
    },
    stop() {
      wanted = false;
      if (rec) { try { rec.stop(); } catch { /* not running */ } }
    },
    get active() { return wanted; },
  };
}
