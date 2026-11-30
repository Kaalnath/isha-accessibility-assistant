// Light, rule-based caption formatting. This is a heuristic, not language understanding:
// it only trims, capitalises, and adds a terminal mark. English only.

const QUESTION_WORDS = new Set(['who', 'what', 'when', 'where', 'why', 'which', 'how', 'whose', 'whom']);
const AUX_WORDS = new Set(['do', 'does', 'did', 'is', 'are', 'was', 'were', 'can', 'could', 'will', 'would', 'should']);

export function looksLikeQuestion(text) {
  const words = text.toLowerCase().replace(/[^a-z'\s]/g, '').split(/\s+/).filter(Boolean);
  if (words.length < 2) return false;
  if (QUESTION_WORDS.has(words[0])) return true;
  return AUX_WORDS.has(words[0]) && words[1] !== 'not' && !words[1].endsWith("n't");
}

export function formatCaption(raw, lang = 'en-US') {
  let text = String(raw ?? '').replace(/\s+/g, ' ').trim();
  if (!text) return '';
  if (!lang.toLowerCase().startsWith('en')) return text;   // never impose English rules on other languages
  text = text.replace(/\bi\b/g, 'I');                       // also fixes i'm, i'll, i've, i'd
  text = text.charAt(0).toUpperCase() + text.slice(1);
  if (!/[.?!…]$/.test(text)) text += looksLikeQuestion(text) ? '?' : '.';
  return text;
}
