// Port of retrieval/wordpiece.py (and WordPiece.swift) - must give identical token IDs.
// Works on Unicode code points.
const WS = /^[ \t\n\r]$|^\p{Zs}$/u;
const CTRL = /^[\p{Cc}\p{Cf}]$/u;
const PUNCT = /^[\p{Pc}\p{Pd}\p{Ps}\p{Pe}\p{Pi}\p{Pf}\p{Po}]$/u;
const MN = /^\p{Mn}$/u;

function isCJK(cp) {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2A6DF) ||
    (cp >= 0x2A700 && cp <= 0x2B73F) || (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
    (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}
function isPunct(ch) {
  const cp = ch.codePointAt(0);
  if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)) return true;
  return PUNCT.test(ch);
}

export class WordPiece {
  constructor(tokenizerJson) {
    const model = tokenizerJson.model;
    this.vocab = new Map(Object.entries(model.vocab));
    this.unk = this.vocab.get('[UNK]'); this.cls = this.vocab.get('[CLS]'); this.sep = this.vocab.get('[SEP]');
    this.maxChars = model.max_input_chars_per_word ?? 100;
  }

  basic(text) {
    let out = '';
    for (const ch of text) {
      const cp = ch.codePointAt(0);
      if (cp === 0 || cp === 0xFFFD || (ch !== '\t' && ch !== '\n' && ch !== '\r' && CTRL.test(ch))) continue;
      if (WS.test(ch)) out += ' ';
      else if (isCJK(cp)) out += ' ' + ch + ' ';
      else out += ch;
    }
    let stripped = '';
    for (const ch of out.toLowerCase().normalize('NFD')) if (!MN.test(ch)) stripped += ch;
    const words = [];
    for (const w of stripped.split(' ')) {
      if (!w) continue;
      let cur = '';
      for (const ch of w) {
        if (isPunct(ch)) { if (cur) { words.push(cur); cur = ''; } words.push(ch); }
        else cur += ch;
      }
      if (cur) words.push(cur);
    }
    return words;
  }

  tokens(text) {
    const ids = [];
    for (const w of this.basic(text)) {
      const cps = Array.from(w);
      if (cps.length > this.maxChars) { ids.push(this.unk); continue; }
      let start = 0; const pieces = []; let bad = false;
      while (start < cps.length) {
        let end = cps.length, found;
        while (start < end) {
          let sub = cps.slice(start, end).join('');
          if (start > 0) sub = '##' + sub;
          if (this.vocab.has(sub)) { found = this.vocab.get(sub); break; }
          end--;
        }
        if (found === undefined) { bad = true; break; }
        pieces.push(found); start = end;
      }
      if (bad) ids.push(this.unk); else ids.push(...pieces);
    }
    return ids;
  }

  encode(text, maxLen = 512) {
    let ids = [this.cls, ...this.tokens(text)];
    if (ids.length > maxLen - 1) ids = ids.slice(0, maxLen - 1);
    ids.push(this.sep);
    return ids;
  }
}
