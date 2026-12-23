// Node DOM-stub harness: executes the embedded gal runtime end-to-end.
// Usage: node _gal_js_runtime.js <path-to-generated-game.html>
// Exits 0 if a full playthrough (start → segments/choices → ending) runs clean.
'use strict';

const fs = require('fs');
const htmlPath = process.argv[2];
if (!htmlPath) { console.error('usage: node _gal_js_runtime.js game.html'); process.exit(2); }
const html = fs.readFileSync(htmlPath, 'utf8').replace(/\r\n/g, '\n');
const m = html.match(/<script>\n([\s\S]*?)\n<\/script>/);
if (!m) { console.error('no <script> block found'); process.exit(2); }
const scriptSrc = m[1];
// STORY is a single JSON line
const sm = html.match(/const STORY = (\{.*\});\n/);
const story = sm ? JSON.parse(sm[1]) : null;

// ── minimal DOM stub ─────────────────────────────────────────────
function makeClassList() {
  const s = new Set();
  return { add: c => s.add(c), remove: c => s.delete(c), contains: c => s.has(c), _set: s };
}
function makeEl(tag) {
  const el = {
    tag, children: [], classList: makeClassList(),
    style: {}, dataset: {}, hidden: false, _innerHTML: '', textContent: '', onclick: null,
    appendChild(ch) { this.children.push(ch); return ch; },
    append(...cs) { cs.forEach(c => this.children.push(c)); },
    addEventListener() {}, removeEventListener() {},
    querySelector(sel) {
      if (sel.startsWith('.')) {
        for (const c of this.children)
          if (c.classList && c.classList.contains(sel.slice(1))) return c;
      }
      return makeEl('auto');
    },
    set innerHTML(v) { this._innerHTML = String(v); this.children = []; },
    get innerHTML() { return this._innerHTML; },
  };
  return el;
}
const byId = {};
function id(name) {
  if (!byId[name]) { byId[name] = makeEl('div'); byId[name]._id = name; }
  return byId[name];
}
// static tree
const sceneEl = id('sceneEl'); sceneEl.classList.add('scene');
const sname = makeEl('div'); sname.classList.add('sname');
const sdesc = makeEl('div'); sdesc.classList.add('sdesc');
sceneEl.children.push(sname, sdesc);
const stage = id('stage'), card = id('card'); stage.children.push(card);
['amb', 'fx', 'hud', 'bar', 'menu', 'toast', 'home', 'homeTitle', 'homeTag',
 'btnStart', 'btnContinue', 'btnGallery', 'btnMenu'].forEach(id);
// make querySelector('.scene') work globally
function querySelector(sel) {
  if (sel.startsWith('#')) return id(sel.slice(1));
  if (sel === '.scene') return sceneEl;
  return makeEl('auto');
}
const documentStub = {
  _clickHandlers: [],
  querySelector,
  createElement: t => makeEl(t),
  createTextNode: t => ({ textContent: String(t), nodeType: 3 }),
  addEventListener(type, fn) { if (type === 'click') this._clickHandlers.push(fn); },
  documentElement: { dataset: {}, style: { setProperty() {} } },
};
const store = new Map();
const localStorageStub = {
  getItem: k => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: k => store.delete(k),
};
const sandbox = {
  document: documentStub, localStorage: localStorageStub,
  setTimeout: fn => { try { fn(); } catch (e) {} return 0; },
  clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
  console,
};
sandbox.window = sandbox;
// 注入内省钩子：把 IIFE 内部的 state 暴露出来供驱动器检测结局/停滞
const hookedSrc = scriptSrc.replace(/\}\)\(\);\s*$/, 'globalThis.__state = state; globalThis.__STORY = STORY;\n})();');
new Function(...Object.keys(sandbox), hookedSrc)(...Object.values(sandbox));
const G = globalThis;

// ── drive a full playthrough ─────────────────────────────────────
function hasClass(el, cls) {
  if (!el) return false;
  if (typeof el.className === 'string' &&
      el.className.split(/\s+/).includes(cls)) return true;
  if (el.classList && el.classList.contains(cls)) return true;
  return false;
}
function hasEnding() {
  for (const c of card.children) if (hasClass(c, 'ending')) return true;
  return false;
}
function choiceButtons() {
  const btns = [];
  for (const c of card.children) {
    if (hasClass(c, 'chips')) {
      for (const b of c.children) if (b && b.onclick && b.textContent) btns.push(b);
    }
  }
  return btns;
}
const clickFn = documentStub._clickHandlers[0];
if (!clickFn) { console.error('no document click handler registered'); process.exit(1); }
function clickAdvance() { clickFn({ target: { closest: () => null } }); }

// 完整游玩：点选项/逐段推进，直到进入结局。用 (nodeId, segIdx) 无进展
// 检测真正的死循环（而非按点击数上限），长剧本也能走到底。
if (typeof byId.btnStart.onclick === 'function') byId.btnStart.onclick();
let advances = 0, sawChoice = false, noProgress = 0, lastSig = '';
const BUDGET = 5000;
while (advances < BUDGET) {
  if (hasEnding()) break;
  const st = G.__state;
  if (st && st.endingsSeen && st.endingsSeen.length) break;
  const btns = choiceButtons();
  if (btns.length) { sawChoice = true; btns[0].onclick(); advances++; noProgress = 0; continue; }
  clickAdvance();
  advances++;
  const cur = st ? st.nodeId + '#' + st.segIdx : '?';
  if (cur === lastSig) { if (++noProgress > 40) break; }
  else { lastSig = cur; noProgress = 0; }
}
const st = G.__state;
const sawEnding = hasEnding() || (st && st.endingsSeen && st.endingsSeen.length > 0);
const result = {
  advances, sawChoice, sawEnding,
  endings_seen: st ? st.endingsSeen : [],
  achievements: st ? [...st.ach] : [],
  nodes_total: story ? Object.keys(story.nodes).length : -1,
  endings_total: story ? (story.endings || []).length : -1,
  startNodeId: story ? story.startNodeId : null,
};
console.log(JSON.stringify(result));
if (!sawEnding) { console.error('FAILED: never reached an ending'); process.exit(1); }
console.log('RUNTIME_OK');
