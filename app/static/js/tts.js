// Text to speech using the browser SpeechSynthesis API.

export function createSpeaker(win = globalThis) {
  const supported = Boolean(win.speechSynthesis && win.SpeechSynthesisUtterance);

  return {
    supported,
    speak(text, { lang = 'en-US', onStart, onEnd, onError } = {}) {
      if (!supported) { onError?.('Spoken output is not supported in this browser.'); return; }
      const synth = win.speechSynthesis;
      synth.cancel();
      const utter = new win.SpeechSynthesisUtterance(text);
      utter.lang = lang;
      utter.onstart = () => onStart?.();
      utter.onend = () => onEnd?.();
      utter.onerror = (e) => {
        if (e.error === 'canceled' || e.error === 'interrupted') { onEnd?.(); return; }
        onError?.(`Spoken output failed (${e.error}). Your device may have no speech voice installed.`);
      };
      synth.speak(utter);
    },
    cancel() { if (supported) win.speechSynthesis.cancel(); },
    hasVoices() { return supported && win.speechSynthesis.getVoices().length > 0; },
  };
}
