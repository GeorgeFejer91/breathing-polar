import {measureLineStats, measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';

const root = document.documentElement;
const nav = document.querySelector('.section-nav');
const menu = nav.querySelector('details');
const summary = menu.querySelector('summary');
const desktop = matchMedia('(min-width:60rem) and (min-height:28rem)');
const stickyHeight = matchMedia('(min-height:17rem)');
const destinations = Array.from(nav.querySelectorAll('a'), link => ({
  link,
  section: document.getElementById(link.hash.slice(1)),
}));

let current;
let scrollFrame;
function updateCurrentSection() {
  scrollFrame = undefined;
  const sectionLine = parseFloat(getComputedStyle(root).scrollPaddingBlockStart) + 24;
  let active = destinations[0];
  for (const destination of destinations) {
    if (destination.section.getBoundingClientRect().top > sectionLine) break;
    active = destination;
  }
  if (scrollY + innerHeight >= root.scrollHeight - 2) {
    // Near the end, several anchors can share the same final scroll position.
    const bookmarked = destinations.find(({link}) => link.hash === location.hash);
    const bounds = bookmarked?.section.getBoundingClientRect();
    active = bounds && bounds.bottom > sectionLine && bounds.top < innerHeight
      ? bookmarked : destinations.at(-1);
  }
  if (active === current) return;
  current?.link.removeAttribute('aria-current');
  active.link.setAttribute('aria-current', 'location');
  current = active;
}

function scheduleCurrentSection() {
  scrollFrame ??= requestAnimationFrame(updateCurrentSection);
}

function updateOffset() {
  const offset = nav.hasAttribute('data-compact') ? nav.offsetHeight : 0;
  root.style.setProperty('--section-nav-offset', `${offset}px`);
  scheduleCurrentSection();
}

function setMenuLayout() {
  const compact = !desktop.matches && stickyHeight.matches;
  nav.toggleAttribute('data-compact', compact);
  if (compact && menu.contains(document.activeElement) && document.activeElement !== summary) {
    summary.focus();
  }
  menu.open = !compact;
  updateOffset();
}

desktop.addEventListener('change', setMenuLayout);
stickyHeight.addEventListener('change', setMenuLayout);
setMenuLayout();
const geometry = new ResizeObserver(updateOffset);
geometry.observe(nav);
geometry.observe(document.querySelector('main'));
window.addEventListener('scroll', scheduleCurrentSection, {passive: true});
window.addEventListener('resize', scheduleCurrentSection);
window.addEventListener('hashchange', scheduleCurrentSection);

function closeCompactMenu() {
  if (nav.hasAttribute('data-compact')) menu.open = false;
}

nav.addEventListener('click', event => {
  if (event.target.closest('a') && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
    closeCompactMenu();
  }
});
nav.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.open && nav.hasAttribute('data-compact')) {
    closeCompactMenu();
    summary.focus();
  }
});
nav.addEventListener('focusout', event => {
  if (!nav.contains(event.relatedTarget)) closeCompactMenu();
});
document.addEventListener('pointerdown', event => {
  if (!nav.contains(event.target)) closeCompactMenu();
});

if ('Segmenter' in Intl) {
  document.fonts.ready.then(() => {
    const preparedLabels = new WeakMap();
    const fitLabels = new ResizeObserver(entries => {
      for (const {target, contentRect} of entries) {
        if (!contentRect.width) continue;
        const style = getComputedStyle(target);
        const font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} Arial`;
        const letterSpacing = parseFloat(style.letterSpacing) || 0;
        const text = target.textContent;
        const cacheKey = `${font}|${letterSpacing}|${text}`;
        if (preparedLabels.get(target)?.key !== cacheKey) {
          preparedLabels.set(target, {key: cacheKey, text: prepareWithSegments(text, font, {letterSpacing})});
        }
        const prepared = preparedLabels.get(target).text;
        const width = Math.max(1, contentRect.width - 1);
        const fits = measureNaturalWidth(prepared) <= width &&
          measureLineStats(prepared, width).lineCount === 1 &&
          parseFloat(style.lineHeight) <= contentRect.height + 1;
        target.dataset.fit = fits ? 'one-line' : 'wrap';
      }
    });
    for (const label of nav.querySelectorAll('a span')) fitLabels.observe(label);
  });
}
