const nodeSlider = document.querySelector('#node-slider');
const nodeCount = document.querySelector('#node-count');
const nodeCaption = document.querySelector('#node-caption');
const nodeBubble = document.querySelector('#node-bubble');
const nodeBubbleAnchor = document.querySelector('#node-bubble-anchor');
const carSlider = document.querySelector('#car-slider');
const carTarget = document.querySelector('#car-target');

function syncNodeControl() {
  const value = Number(nodeSlider.value);
  const fraction = (value - Number(nodeSlider.min)) / (Number(nodeSlider.max) - Number(nodeSlider.min));
  const percent = fraction * 100;
  nodeCount.textContent = String(value);
  nodeCaption.textContent = `${value} ${value === 1 ? 'node' : 'nodes'} distributed`;
  nodeBubble.value = String(value);
  nodeBubble.textContent = String(value);
  nodeSlider.style.setProperty('--slider-pct', `${percent}%`);
  nodeBubbleAnchor.style.setProperty('--bubble-pct', `${6 + fraction * 88}%`);
  nodeBubbleAnchor.classList.remove('bump');
  void nodeBubbleAnchor.offsetWidth;
  nodeBubbleAnchor.classList.add('bump');
}

nodeSlider.addEventListener('input', syncNodeControl);
syncNodeControl();

carSlider.addEventListener('input', () => {
  carTarget.textContent = carSlider.value;
  const fraction = (Number(carSlider.value) - Number(carSlider.min)) / (Number(carSlider.max) - Number(carSlider.min));
  carSlider.style.setProperty('--slider-pct', `${fraction * 100}%`);
});
carTarget.textContent = carSlider.value;
carSlider.style.setProperty('--slider-pct', `${((Number(carSlider.value) - Number(carSlider.min)) / (Number(carSlider.max) - Number(carSlider.min))) * 100}%`);
