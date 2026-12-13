const sectionLinks = [...document.querySelectorAll('.nav-links a')];
const sections = sectionLinks
  .map(link => document.querySelector(link.getAttribute('href')))
  .filter(Boolean);
const progressBar = document.querySelector('.scroll-progress i');
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Reveal content in small, staggered groups as it enters the viewport.
const revealItems = document.querySelectorAll(
  '.section-heading, .workspace-card, .research-copy, .research-steps, .workflow-top, .workflow-line > div, .footer'
);
revealItems.forEach((item, index) => {
  item.classList.add('reveal');
  if (item.matches('.workspace-card')) {
    item.style.setProperty('--reveal-delay', `${(index % 4) * 90}ms`);
  }
});

if ('IntersectionObserver' in window && !reduceMotion) {
  const revealObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('is-visible');
        revealObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.14, rootMargin: '0px 0px -35px 0px' });
  revealItems.forEach(item => revealObserver.observe(item));
} else {
  revealItems.forEach(item => item.classList.add('is-visible'));
}

// Keep the section navigation and fine top progress line in sync with scrolling.
let scrollQueued = false;
function updateScrollState() {
  const scrollable = document.documentElement.scrollHeight - window.innerHeight;
  progressBar.style.transform = `scaleX(${scrollable > 0 ? window.scrollY / scrollable : 0})`;
  scrollQueued = false;
}
window.addEventListener('scroll', () => {
  if (!scrollQueued) {
    requestAnimationFrame(updateScrollState);
    scrollQueued = true;
  }
}, { passive: true });
updateScrollState();

if ('IntersectionObserver' in window) {
  const navObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      sectionLinks.forEach(link => {
        const active = link.getAttribute('href') === `#${entry.target.id}`;
        link.classList.toggle('active', active);
        if (active) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      });
    });
  }, { rootMargin: '-25% 0px -60% 0px' });
  sections.forEach(section => navObserver.observe(section));
}

// A soft click ripple gives buttons tactile feedback without blocking navigation.
if (!reduceMotion) {
  document.querySelectorAll('.button, .nav-cta, .workspace-card > a').forEach(control => {
    control.addEventListener('click', event => {
      const bounds = control.getBoundingClientRect();
      const diameter = Math.max(bounds.width, bounds.height) * 1.5;
      const ripple = document.createElement('span');
      ripple.className = 'ripple';
      ripple.style.width = ripple.style.height = `${diameter}px`;
      ripple.style.left = `${event.clientX - bounds.left - diameter / 2}px`;
      ripple.style.top = `${event.clientY - bounds.top - diameter / 2}px`;
      control.append(ripple);
      ripple.addEventListener('animationend', () => ripple.remove(), { once: true });
    });
  });
}

// Slight pointer parallax adds depth to the illustration on desktop only.
const hero = document.querySelector('.hero');
const city = document.querySelector('.city-scene');
if (!reduceMotion && matchMedia('(pointer: fine)').matches) {
  hero.addEventListener('pointermove', event => {
    const bounds = hero.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width - 0.5;
    const y = (event.clientY - bounds.top) / bounds.height - 0.5;
    city.style.transform = `translate3d(${x * -8}px, ${y * -6}px, 0)`;
  });
  hero.addEventListener('pointerleave', () => {
    city.style.transform = 'translate3d(0, 0, 0)';
  });
}
