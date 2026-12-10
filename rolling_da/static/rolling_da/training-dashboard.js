const METRIC_COLORS = [
  '#bb4d2f', '#24647a', '#8a6f2a', '#5b4b8a', '#27815d', '#9b3f68',
  '#51718e', '#8d5935', '#4d7d3c', '#765b4f', '#3f7775', '#6c657f',
];

const VIRIDIS = [
  [0.00, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.50, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1.00, [253, 231, 37]],
];

const ERROR_COLORS = [
  [0.00, [33, 102, 172]],
  [0.50, [247, 247, 247]],
  [1.00, [178, 24, 43]],
];

function interpolateColor(stops, value) {
  const clamped = Math.max(0, Math.min(1, value));
  let upper = stops.findIndex(([position]) => position >= clamped);
  if (upper <= 0) return stops[0][1];
  if (upper === -1) return stops.at(-1)[1];
  const [lowPosition, low] = stops[upper - 1];
  const [highPosition, high] = stops[upper];
  const amount = (clamped - lowPosition) / (highPosition - lowPosition);
  return low.map((component, index) => Math.round(component + amount * (high[index] - component)));
}

function formatNumber(value) {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'n/a';
  const absolute = Math.abs(value);
  return absolute !== 0 && (absolute < 0.001 || absolute >= 1000)
    ? value.toExponential(4)
    : value.toFixed(5);
}

class RollingDaMetrics extends HTMLElement {
  connectedCallback() {
    this.source = document.getElementById(this.dataset.source);
    if (!this.source) return;
    this.selectedMetrics = new Set();
    this.knownMetrics = new Set();
    this.xAxis = 'step';
    this.scale = 'log';
    this.pageIndex = 0;
    this.plots = new Map();
    if (!window.Plotly) {
      this.textContent = 'Interactive metric charts could not be loaded.';
      return;
    }
    this.makeCharts();
    this.update();
    this.observer = new MutationObserver(() => this.update());
    this.observer.observe(this.source, {childList: true, characterData: true, subtree: true});
    this.resizeObserver = new ResizeObserver(() => {
      if (this.pageCapacity !== this.metricsPerPage()) {
        this.renderPlots();
        return;
      }
      for (const {plot} of this.plots.values()) window.Plotly.Plots.resize(plot);
      this.goToPage(this.pageIndex, false);
    });
    this.resizeObserver.observe(this);
  }

  disconnectedCallback() {
    this.observer?.disconnect();
    this.resizeObserver?.disconnect();
    for (const {plot} of this.plots.values()) window.Plotly?.purge(plot);
  }

  makeCharts() {
    this.replaceChildren();
    const section = document.createElement('section');
    section.className = 'metric-chart';
    const header = document.createElement('div');
    header.className = 'metric-chart__header';
    const heading = document.createElement('h3');
    heading.textContent = 'Metric histories';
    const controls = document.createElement('div');
    controls.className = 'metric-chart__controls';

    const axisControl = document.createElement('div');
    axisControl.className = 'metric-toggle-control';
    axisControl.setAttribute('aria-label', 'Horizontal axis');
    const axisLabel = document.createElement('span');
    axisLabel.textContent = 'X-axis';
    axisControl.append(axisLabel);
    this.axisButtons = {};
    for (const axis of ['step', 'epoch']) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = axis === 'step' ? 'Step' : 'Epoch';
      button.addEventListener('click', () => this.setXAxis(axis));
      this.axisButtons[axis] = button;
      axisControl.append(button);
    }

    const scaleControl = document.createElement('div');
    scaleControl.className = 'metric-toggle-control';
    scaleControl.setAttribute('aria-label', 'Vertical scale');
    const scaleLabel = document.createElement('span');
    scaleLabel.textContent = 'Y-scale';
    scaleControl.append(scaleLabel);
    this.scaleButtons = {};
    for (const scale of ['linear', 'log']) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = scale === 'linear' ? 'Linear' : 'Log';
      button.addEventListener('click', () => this.setScale(scale));
      this.scaleButtons[scale] = button;
      scaleControl.append(button);
    }

    this.metricPicker = document.createElement('details');
    this.metricPicker.className = 'metric-picker';
    this.metricSummary = document.createElement('summary');
    this.metricOptions = document.createElement('div');
    this.metricOptions.className = 'metric-picker__options';
    this.metricPicker.append(this.metricSummary, this.metricOptions);
    this.pageControls = document.createElement('div');
    this.pageControls.className = 'metric-page-controls';
    this.previousPage = document.createElement('button');
    this.previousPage.type = 'button';
    this.previousPage.textContent = 'Previous';
    this.previousPage.addEventListener('click', () => this.goToPage(this.pageIndex - 1));
    this.pageStatus = document.createElement('span');
    this.nextPage = document.createElement('button');
    this.nextPage.type = 'button';
    this.nextPage.textContent = 'Next';
    this.nextPage.addEventListener('click', () => this.goToPage(this.pageIndex + 1));
    this.pageControls.append(this.previousPage, this.pageStatus, this.nextPage);
    controls.append(axisControl, scaleControl, this.metricPicker, this.pageControls);

    this.plotPages = document.createElement('div');
    this.plotPages.className = 'metric-pages';
    this.plotPages.setAttribute('data-ignore', '');
    this.plotPages.addEventListener('scroll', () => {
      window.cancelAnimationFrame(this.scrollFrame);
      this.scrollFrame = window.requestAnimationFrame(() => {
        const width = this.plotPages.clientWidth;
        if (!width) return;
        const pageCount = Math.max(1, this.pageCount || 1);
        this.pageIndex = Math.max(0, Math.min(pageCount - 1, Math.round(this.plotPages.scrollLeft / width)));
        this.updatePageControls();
      });
    });
    header.append(heading, controls);
    section.append(header, this.plotPages);
    this.append(section);
    this.updateControlStates();
  }

  updateControlStates() {
    for (const [axis, button] of Object.entries(this.axisButtons)) {
      const active = this.xAxis === axis;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    }
    for (const [scale, button] of Object.entries(this.scaleButtons)) {
      const active = this.scale === scale;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    }
    this.metricSummary.textContent = `Metrics (${this.selectedMetrics.size})`;
    this.updatePageControls();
  }

  updatePageControls() {
    const pageCount = Math.max(1, this.pageCount || 1);
    this.pageIndex = Math.max(0, Math.min(pageCount - 1, this.pageIndex));
    this.pageStatus.textContent = `Page ${this.pageIndex + 1} of ${pageCount}`;
    this.previousPage.disabled = this.pageIndex === 0;
    this.nextPage.disabled = this.pageIndex >= pageCount - 1;
  }

  goToPage(index, smooth = true) {
    const pageCount = Math.max(1, this.pageCount || 1);
    this.pageIndex = Math.max(0, Math.min(pageCount - 1, index));
    this.plotPages.scrollTo({
      left: this.pageIndex * this.plotPages.clientWidth,
      behavior: smooth ? 'smooth' : 'auto',
    });
    this.updatePageControls();
  }

  metricsPerPage() {
    if (window.matchMedia('(max-width: 600px)').matches) return 2;
    if (window.matchMedia('(max-width: 900px)').matches) return 4;
    return 6;
  }

  setXAxis(axis) {
    if (this.xAxis === axis || this.axisButtons[axis].disabled) return;
    this.xAxis = axis;
    this.updateControlStates();
    this.renderPlots();
  }

  setScale(scale) {
    if (this.scale === scale) return;
    this.scale = scale;
    this.updateControlStates();
    for (const {plot} of this.plots.values()) {
      window.Plotly.relayout(plot, {'yaxis.type': scale, 'yaxis.autorange': true});
    }
  }

  updateMetricOptions(series) {
    this.metricOptions.replaceChildren();
    for (const item of series) {
      const label = document.createElement('label');
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.checked = this.selectedMetrics.has(item.name);
      checkbox.addEventListener('change', () => {
        if (!checkbox.checked && this.selectedMetrics.size === 1) {
          checkbox.checked = true;
          return;
        }
        if (checkbox.checked) this.selectedMetrics.add(item.name);
        else this.selectedMetrics.delete(item.name);
        this.updateControlStates();
        this.renderPlots();
      });
      label.append(checkbox, item.name);
      this.metricOptions.append(label);
    }
  }

  update() {
    const metrics = JSON.parse(this.source.textContent);
    this.series = [...(metrics.training || []), ...(metrics.validation || [])];
    const names = new Set(this.series.map(item => item.name));
    for (const name of names) {
      if (!this.knownMetrics.has(name)) this.selectedMetrics.add(name);
    }
    for (const name of this.selectedMetrics) {
      if (!names.has(name)) this.selectedMetrics.delete(name);
    }
    const optionsChanged = [...names].join('\0') !== [...this.knownMetrics].join('\0');
    this.knownMetrics = names;
    if (optionsChanged) this.updateMetricOptions(this.series);

    const epochAvailable = this.series.some(item =>
      item.points.some(point => Number.isFinite(point[1]))
    );
    this.axisButtons.epoch.disabled = !epochAvailable;
    if (!epochAvailable) this.xAxis = 'step';
    this.updateControlStates();
    this.renderPlots();
  }

  renderPlots() {
    const axisIndex = this.xAxis === 'step' ? 0 : 1;
    const selected = this.series.filter(item => this.selectedMetrics.has(item.name));
    const selectedNames = new Set(selected.map(item => item.name));
    for (const [name, elements] of this.plots) {
      if (selectedNames.has(name)) continue;
      window.Plotly.purge(elements.plot);
      elements.tile.remove();
      this.plots.delete(name);
    }

    this.pageCapacity = this.metricsPerPage();
    const columnCount = this.pageCapacity / 2;
    const pages = [];
    this.plotPages.replaceChildren();
    for (const [itemIndex, item] of selected.entries()) {
      let elements = this.plots.get(item.name);
      if (!elements) {
        const tile = document.createElement('section');
        tile.className = 'metric-tile';
        const heading = document.createElement('h4');
        heading.textContent = item.name;
        const plot = document.createElement('div');
        plot.className = 'metric-plot';
        tile.append(heading, plot);
        elements = {tile, plot};
        this.plots.set(item.name, elements);
      }
      const pageIndex = Math.floor(itemIndex / this.pageCapacity);
      if (!pages[pageIndex]) {
        pages[pageIndex] = document.createElement('div');
        pages[pageIndex].className = 'metric-page';
        pages[pageIndex].style.setProperty('--metric-columns', columnCount);
        this.plotPages.append(pages[pageIndex]);
      }
      pages[pageIndex].append(elements.tile);
    }

    for (const item of selected) {
      const elements = this.plots.get(item.name);
      const colorIndex = this.series.indexOf(item);
      const points = item.points.filter(point => Number.isFinite(point[axisIndex]));
      const trace = {
        type: 'scatter',
        mode: 'lines',
        name: item.name,
        uid: item.name,
        x: points.map(point => point[axisIndex]),
        y: points.map(point => point[2]),
        line: {
          color: METRIC_COLORS[colorIndex % METRIC_COLORS.length],
          width: item.name.endsWith('loss') ? 2 : 1,
        },
        hovertemplate: 'value %{y:.6g}<extra></extra>',
      };
      window.Plotly.react(elements.plot, [trace], {
        autosize: true,
        height: 300,
        margin: {l: 44, r: 4, t: 4, b: 32, pad: 0, autoexpand: false},
        paper_bgcolor: '#faf9f5',
        plot_bgcolor: '#faf9f5',
        font: {color: '#61717c', family: 'system-ui, sans-serif', size: 11},
        hovermode: 'closest',
        showlegend: false,
        uirevision: `rolling-da-metrics:${item.name}:${this.xAxis}`,
        xaxis: {
          automargin: false,
          title: {text: this.xAxis, standoff: 2},
          gridcolor: '#d4cdbf',
          zerolinecolor: '#aaa294',
        },
        yaxis: {
          automargin: false,
          title: {text: 'value', standoff: 2},
          type: this.scale,
          gridcolor: '#d4cdbf',
          zerolinecolor: '#aaa294',
        },
      }, {
        responsive: true,
        scrollZoom: true,
        displaylogo: false,
        doubleClick: 'reset+autosize',
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      });
    }
    this.pageCount = pages.length;
    this.goToPage(this.pageIndex, false);
  }
}

class RollingDaTrainingSampleReel extends HTMLElement {
  static observedAttributes = ['playhead', 'visible-count', 'color-min', 'color-max', 'error-extent'];

  connectedCallback() {
    this.source = document.getElementById(this.dataset.source);
    if (!this.source) return;
    this.loadPayload();
    this.observer = new MutationObserver(() => this.loadPayload());
    this.observer.observe(this.source, {childList: true, characterData: true, subtree: true});
  }

  disconnectedCallback() {
    this.observer?.disconnect();
  }

  attributeChangedCallback(name) {
    if (!this.payload) return;
    if (name === 'playhead' || name === 'visible-count') this.updateVisibility();
    else this.drawHeatmaps();
  }

  loadPayload() {
    this.payload = JSON.parse(this.source.textContent);
    this.querySelector('.reel-output')?.remove();
    this.frameTiles = this.payload.frames.map(() => []);
    this.strips = [];
    const output = document.createElement('div');
    output.className = 'reel-output';
    this.warning = document.createElement('p');
    this.warning.className = 'scale-warning';
    this.warning.hidden = true;
    this.readout = document.createElement('div');
    this.readout.className = 'reel-readout';
    this.readout.textContent = `t_global ${formatNumber(this.payload.t_global)}. Move over a heatmap to inspect exact latent values.`;
    this.legends = document.createElement('div');
    this.legends.className = 'reel-legends';
    this.stack = document.createElement('div');
    this.stack.className = 'reel-stack';
    ['x', 'xt', 'xhat', 'error'].forEach(kind => this.stack.append(this.makeTrack(kind)));
    output.append(this.warning, this.readout, this.legends, this.stack);
    this.append(output);
    this.updateVisibility();
    this.drawHeatmaps();
  }

  makeTrack(kind) {
    const track = document.createElement('section');
    track.className = `reel-track reel-track--${kind}`;
    const heading = document.createElement('div');
    heading.className = 'reel-track__heading';
    const labels = {x: 'x (target)', xt: 'xt (noised)', xhat: 'xhat (prediction)', error: 'xhat - x'};
    heading.innerHTML = `<span>${labels[kind]}</span>`;
    const strip = document.createElement('div');
    strip.className = 'reel-strip';
    this.payload.frames.forEach(frame => strip.append(this.makeFrame(frame, kind)));
    this.strips.push(strip);
    track.append(heading, strip);
    return track;
  }

  makeFrame(frame, kind) {
    const tile = document.createElement('article');
    tile.className = 'reel-frame';
    tile.dataset.frame = frame.index;
    const correlation = formatNumber(frame.correlation);
    tile.innerHTML = `
      <div class="reel-frame__heading">
        <h3>${frame.datetime}</h3>
        <span class="frame-kind">t ${formatNumber(frame.t)} / σ ${formatNumber(frame.noise_scale)}</span>
      </div>
      <div class="heatmap-panel">
        <canvas></canvas><i class="crosshair-x"></i><i class="crosshair-y"></i>
      </div>
      <div class="frame-stats"><span>RMSE ${formatNumber(frame.rmse)}</span><span>corr ${correlation}</span></div>
    `;
    const canvas = tile.querySelector('canvas');
    canvas.width = this.payload.shape[1];
    canvas.height = this.payload.shape[0];
    canvas.dataset.kind = kind;
    canvas.addEventListener('pointermove', event => this.inspect(event, frame.index));
    canvas.addEventListener('pointerleave', () => this.clearInspection(frame.index));
    this.frameTiles[frame.index].push(tile);
    return tile;
  }

  numberAttribute(name, fallback) {
    const attribute = this.getAttribute(name);
    if (attribute === null || attribute.trim() === '') return fallback;
    const value = Number(attribute);
    return Number.isFinite(value) ? value : fallback;
  }

  updateVisibility() {
    if (!this.frameTiles?.length) return;
    const count = this.frameTiles.length;
    const playhead = Math.max(0, Math.min(count - 1, Math.trunc(this.numberAttribute('playhead', 0))));
    const visible = Math.max(1, Math.min(count, Math.trunc(this.numberAttribute('visible-count', 1))));
    this.strips.forEach(strip => {
      strip.style.setProperty('--visible-count', visible);
      strip.style.maxWidth = `${visible * 320 + (visible - 1) * 12}px`;
    });
    this.frameTiles.forEach((tiles, index) => {
      const offset = (index - playhead + count) % count;
      tiles.forEach(tile => {
        tile.hidden = offset >= visible;
        tile.style.order = offset;
      });
      if (offset >= visible) this.clearInspection(index);
    });
  }

  drawHeatmaps() {
    if (!this.frameTiles?.length) return;
    const minimum = this.numberAttribute('color-min', this.payload.limits.color_min);
    const maximum = this.numberAttribute('color-max', this.payload.limits.color_max);
    const errorExtent = this.numberAttribute('error-extent', this.payload.limits.error_extent);
    const valid = maximum > minimum && errorExtent > 0;
    this.warning.hidden = valid;
    this.warning.textContent = valid ? '' : 'Colormap maximum must exceed minimum and error magnitude must be positive.';
    if (!valid) return;

    this.frameTiles.forEach((tiles, frameIndex) => {
      const x = this.payload.x[frameIndex];
      const xt = this.payload.xt[frameIndex];
      const xhat = this.payload.xhat[frameIndex];
      for (const tile of tiles) {
        const canvas = tile.querySelector('canvas');
        const context = canvas.getContext('2d');
        const image = context.createImageData(canvas.width, canvas.height);
        for (let row = 0; row < canvas.height; row++) {
          for (let column = 0; column < canvas.width; column++) {
            const xValue = x[row][column];
            const xtValue = xt[row][column];
            const xhatValue = xhat[row][column];
            let value;
            let normalized;
            let palette;
            if (canvas.dataset.kind === 'x') value = xValue;
            else if (canvas.dataset.kind === 'xt') value = xtValue;
            else if (canvas.dataset.kind === 'xhat') value = xhatValue;
            else value = xhatValue - xValue;
            if (canvas.dataset.kind === 'error') {
              normalized = (value + errorExtent) / (2 * errorExtent);
              palette = ERROR_COLORS;
            } else {
              normalized = (value - minimum) / (maximum - minimum);
              palette = VIRIDIS;
            }
            const color = interpolateColor(palette, normalized);
            const offset = (row * canvas.width + column) * 4;
            image.data[offset] = color[0];
            image.data[offset + 1] = color[1];
            image.data[offset + 2] = color[2];
            image.data[offset + 3] = 255;
          }
        }
        context.putImageData(image, 0, 0);
      }
    });
    this.drawLegends(minimum, maximum, errorExtent);
  }

  drawLegends(minimum, maximum, errorExtent) {
    this.legends.replaceChildren(
      this.makeLegend('x / xt / xhat', VIRIDIS, minimum, maximum),
      this.makeLegend('xhat - x', ERROR_COLORS, -errorExtent, errorExtent),
    );
  }

  makeLegend(title, palette, minimum, maximum) {
    const legend = document.createElement('div');
    legend.className = 'color-legend';
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 1;
    const image = canvas.getContext('2d').createImageData(canvas.width, 1);
    for (let index = 0; index < canvas.width; index++) {
      const color = interpolateColor(palette, index / (canvas.width - 1));
      image.data.set([...color, 255], index * 4);
    }
    canvas.getContext('2d').putImageData(image, 0, 0);
    const low = document.createElement('span');
    low.textContent = formatNumber(minimum);
    const label = document.createElement('strong');
    label.textContent = title;
    const high = document.createElement('span');
    high.textContent = formatNumber(maximum);
    legend.append(canvas, low, label, high);
    return legend;
  }

  inspect(event, frameIndex) {
    const canvas = event.currentTarget;
    const bounds = canvas.getBoundingClientRect();
    const column = Math.max(0, Math.min(canvas.width - 1, Math.floor((event.clientX - bounds.left) / bounds.width * canvas.width)));
    const row = Math.max(0, Math.min(canvas.height - 1, Math.floor((event.clientY - bounds.top) / bounds.height * canvas.height)));
    const x = this.payload.x[frameIndex][row][column];
    const xt = this.payload.xt[frameIndex][row][column];
    const xhat = this.payload.xhat[frameIndex][row][column];
    const error = xhat - x;
    const frame = this.payload.frames[frameIndex];
    this.readout.innerHTML = `
      <span><strong>${frame.datetime}</strong> channel ${this.payload.channel}, row ${row}, column ${column}</span>
      <span>t_global <strong>${formatNumber(this.payload.t_global)}</strong>, t <strong>${formatNumber(frame.t)}</strong>, σ <strong>${formatNumber(frame.noise_scale)}</strong></span>
      <span>x <strong>${formatNumber(x)}</strong></span>
      <span>xt <strong>${formatNumber(xt)}</strong></span>
      <span>xhat <strong>${formatNumber(xhat)}</strong></span>
      <span>error <strong>${formatNumber(error)}</strong></span>
    `;
    for (const tile of this.frameTiles[frameIndex]) {
      const panel = tile.querySelector('.heatmap-panel');
      const target = panel.querySelector('canvas');
      const xLine = panel.querySelector('.crosshair-x');
      const yLine = panel.querySelector('.crosshair-y');
      xLine.style.display = 'block';
      xLine.style.left = `${target.offsetLeft + (column + 0.5) / target.width * target.clientWidth}px`;
      xLine.style.top = `${target.offsetTop}px`;
      xLine.style.height = `${target.clientHeight}px`;
      yLine.style.display = 'block';
      yLine.style.left = `${target.offsetLeft}px`;
      yLine.style.top = `${target.offsetTop + (row + 0.5) / target.height * target.clientHeight}px`;
      yLine.style.width = `${target.clientWidth}px`;
    }
  }

  clearInspection(frameIndex) {
    this.frameTiles?.[frameIndex]?.forEach(tile => {
      tile.querySelectorAll('.crosshair-x, .crosshair-y').forEach(line => { line.style.display = 'none'; });
    });
  }
}

class RollingDaRolloutReel extends HTMLElement {
  static observedAttributes = ['playhead', 'visible-count', 'color-min', 'color-max', 'error-extent'];

  connectedCallback() {
    const source = document.getElementById(this.dataset.source);
    if (!source) return;
    this.payload = JSON.parse(source.textContent);
    this.frameTiles = this.payload.frames.map(() => []);
    this.tracks = [];
    this.strips = [];

    const output = document.createElement('div');
    output.className = 'reel-output';
    this.warning = document.createElement('p');
    this.warning.className = 'scale-warning';
    this.warning.hidden = true;
    this.readout = document.createElement('div');
    this.readout.className = 'reel-readout';
    this.readout.textContent = `${this.payload.start_datetime} to ${this.payload.end_datetime}. Move over a heatmap to inspect exact values.`;
    this.legends = document.createElement('div');
    this.legends.className = 'reel-legends';
    this.stack = document.createElement('div');
    this.stack.className = 'reel-stack';

    this.addTrack('Ground truth', 'ground-truth', this.payload.ground_truth, null);
    this.payload.models.forEach((model, modelIndex) => {
      this.addTrack(model.label, 'model', model.values, modelIndex);
    });
    this.payload.models.forEach((model, modelIndex) => {
      this.addTrack(`${model.label} - ground truth`, 'model-error', model.values, modelIndex);
    });
    this.handleKeydown = event => {
      const target = event.target;
      if (
        target instanceof HTMLElement
        && (target.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(target.tagName))
      ) return;
      const controlId = {
        ArrowLeft: 'rollout-previous',
        ArrowRight: 'rollout-next',
        Space: 'rollout-play',
      }[event.code];
      if (!controlId) return;
      event.preventDefault();
      document.getElementById(controlId)?.click();
    };
    document.addEventListener('keydown', this.handleKeydown);
    output.append(this.warning, this.readout, this.legends, this.stack);
    this.append(output);
    this.updateVisibility();
    this.drawHeatmaps();
  }

  disconnectedCallback() {
    if (this.handleKeydown) document.removeEventListener('keydown', this.handleKeydown);
  }

  attributeChangedCallback(name) {
    if (!this.payload) return;
    if (name === 'playhead' || name === 'visible-count') this.updateVisibility();
    else this.drawHeatmaps();
  }

  addTrack(label, kind, values, modelIndex) {
    const trackIndex = this.tracks.length;
    this.tracks.push({kind, values, modelIndex});
    const track = document.createElement('section');
    track.className = `reel-track reel-track--${kind}`;
    const heading = document.createElement('div');
    heading.className = 'reel-track__heading';
    const headingLabel = document.createElement('span');
    headingLabel.textContent = label;
    heading.append(headingLabel);
    if (kind === 'model') {
      const model = this.payload.models[modelIndex];
      const selector = document.createElement('select');
      selector.className = 'reel-track__trajectory-selector';
      selector.setAttribute('aria-label', `Trajectory for ${model.label}`);
      const meanOption = document.createElement('option');
      meanOption.value = 'mean';
      meanOption.textContent = 'Ensemble mean';
      selector.append(meanOption);
      model.member_ids.forEach(memberId => {
        const option = document.createElement('option');
        option.value = String(memberId);
        option.textContent = `Member ${memberId}`;
        selector.append(option);
      });
      selector.value = model.selection;
      selector.addEventListener('change', () => {
        const url = new URL(window.location.href);
        url.searchParams.set(`trajectory_${model.id}`, selector.value);
        window.location.assign(url);
      });
      heading.append(selector);
    }
    const strip = document.createElement('div');
    strip.className = 'reel-strip';
    this.payload.frames.forEach(frame => strip.append(this.makeFrame(frame, trackIndex)));
    this.strips.push(strip);
    track.append(heading, strip);
    this.stack.append(track);
  }

  makeFrame(frame, trackIndex) {
    const descriptor = this.tracks[trackIndex];
    const tile = document.createElement('article');
    tile.className = 'reel-frame';
    const heading = document.createElement('div');
    heading.className = 'reel-frame__heading';
    const title = document.createElement('h3');
    title.textContent = frame.datetime;
    const phase = document.createElement('span');
    const modelFrame = descriptor.modelIndex === null
      ? null
      : this.payload.models[descriptor.modelIndex].frames[frame.index];
    const phaseName = modelFrame?.phase ?? 'truth';
    phase.className = `frame-kind${phaseName === 'initialized' ? ' frame-kind--conditioning' : ''}`;
    phase.textContent = phaseName;
    heading.append(title, phase);
    const panel = document.createElement('div');
    panel.className = 'heatmap-panel';
    const canvas = document.createElement('canvas');
    canvas.width = this.payload.shape[1];
    canvas.height = this.payload.shape[0];
    canvas.dataset.track = trackIndex;
    const crosshairX = document.createElement('i');
    crosshairX.className = 'crosshair-x';
    const crosshairY = document.createElement('i');
    crosshairY.className = 'crosshair-y';
    panel.append(canvas, crosshairX, crosshairY);
    tile.append(heading, panel);

    if (descriptor.modelIndex !== null) {
      const statistics = document.createElement('div');
      statistics.className = 'frame-stats';
      statistics.textContent = `RMSE ${formatNumber(modelFrame.rmse)}   corr ${formatNumber(modelFrame.correlation)}`;
      tile.append(statistics);
    }
    canvas.addEventListener('pointermove', event => this.inspect(event, frame.index));
    canvas.addEventListener('pointerleave', () => this.clearInspection(frame.index));
    this.frameTiles[frame.index].push(tile);
    return tile;
  }

  numberAttribute(name, fallback) {
    const attribute = this.getAttribute(name);
    if (attribute === null || attribute.trim() === '') return fallback;
    const value = Number(attribute);
    return Number.isFinite(value) ? value : fallback;
  }

  updateVisibility() {
    if (!this.frameTiles?.length) return;
    const count = this.frameTiles.length;
    const playhead = Math.max(0, Math.min(count - 1, Math.trunc(this.numberAttribute('playhead', 0))));
    const visible = Math.max(1, Math.min(count, Math.trunc(this.numberAttribute('visible-count', 1))));
    this.strips.forEach(strip => {
      strip.style.setProperty('--visible-count', visible);
      strip.style.maxWidth = `${visible * 320 + (visible - 1) * 12}px`;
    });
    this.frameTiles.forEach((tiles, index) => {
      const offset = (index - playhead + count) % count;
      tiles.forEach(tile => {
        tile.hidden = offset >= visible;
        tile.style.order = offset;
      });
      if (offset >= visible) this.clearInspection(index);
    });
  }

  drawHeatmaps() {
    if (!this.frameTiles?.length) return;
    const minimum = this.numberAttribute('color-min', this.payload.limits.color_min);
    const maximum = this.numberAttribute('color-max', this.payload.limits.color_max);
    const errorExtent = this.numberAttribute('error-extent', this.payload.limits.error_extent);
    const valid = maximum > minimum && errorExtent > 0;
    this.warning.hidden = valid;
    this.warning.textContent = valid ? '' : 'Colormap maximum must exceed minimum and error magnitude must be positive.';
    if (!valid) return;

    this.frameTiles.forEach((tiles, frameIndex) => {
      tiles.forEach(tile => {
        const canvas = tile.querySelector('canvas');
        const descriptor = this.tracks[Number(canvas.dataset.track)];
        const values = descriptor.values[frameIndex];
        const target = this.payload.ground_truth[frameIndex];
        const image = canvas.getContext('2d').createImageData(canvas.width, canvas.height);
        for (let row = 0; row < canvas.height; row++) {
          for (let column = 0; column < canvas.width; column++) {
            const value = descriptor.kind === 'model-error' ? values[row][column] - target[row][column] : values[row][column];
            const normalized = descriptor.kind === 'model-error'
              ? (value + errorExtent) / (2 * errorExtent)
              : (value - minimum) / (maximum - minimum);
            const color = interpolateColor(descriptor.kind === 'model-error' ? ERROR_COLORS : VIRIDIS, normalized);
            const offset = (row * canvas.width + column) * 4;
            image.data.set([...color, 255], offset);
          }
        }
        canvas.getContext('2d').putImageData(image, 0, 0);
      });
    });
    this.legends.replaceChildren(
      this.makeLegend('ground truth / models', VIRIDIS, minimum, maximum),
      this.makeLegend('model - ground truth', ERROR_COLORS, -errorExtent, errorExtent),
    );
  }

  makeLegend(title, palette, minimum, maximum) {
    const legend = document.createElement('div');
    legend.className = 'color-legend';
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 1;
    const image = canvas.getContext('2d').createImageData(canvas.width, 1);
    for (let index = 0; index < canvas.width; index++) {
      image.data.set([...interpolateColor(palette, index / (canvas.width - 1)), 255], index * 4);
    }
    canvas.getContext('2d').putImageData(image, 0, 0);
    const low = document.createElement('span');
    low.textContent = formatNumber(minimum);
    const label = document.createElement('strong');
    label.textContent = title;
    const high = document.createElement('span');
    high.textContent = formatNumber(maximum);
    legend.append(canvas, low, label, high);
    return legend;
  }

  inspect(event, frameIndex) {
    const canvas = event.currentTarget;
    const bounds = canvas.getBoundingClientRect();
    const column = Math.max(0, Math.min(canvas.width - 1, Math.floor((event.clientX - bounds.left) / bounds.width * canvas.width)));
    const row = Math.max(0, Math.min(canvas.height - 1, Math.floor((event.clientY - bounds.top) / bounds.height * canvas.height)));
    const target = this.payload.ground_truth[frameIndex][row][column];
    const values = [`${this.payload.frames[frameIndex].datetime}, channel ${this.payload.channel}, row ${row}, column ${column}`, `ground truth ${formatNumber(target)}`];
    this.payload.models.forEach(model => {
      const prediction = model.values[frameIndex][row][column];
      values.push(`${model.label} ${formatNumber(prediction)} / error ${formatNumber(prediction - target)}`);
    });
    this.readout.replaceChildren(...values.map(value => {
      const span = document.createElement('span');
      span.textContent = value;
      return span;
    }));
    this.frameTiles[frameIndex].forEach(tile => {
      const panel = tile.querySelector('.heatmap-panel');
      const targetCanvas = panel.querySelector('canvas');
      const xLine = panel.querySelector('.crosshair-x');
      const yLine = panel.querySelector('.crosshair-y');
      xLine.style.display = 'block';
      xLine.style.left = `${targetCanvas.offsetLeft + (column + 0.5) / targetCanvas.width * targetCanvas.clientWidth}px`;
      xLine.style.top = `${targetCanvas.offsetTop}px`;
      xLine.style.height = `${targetCanvas.clientHeight}px`;
      yLine.style.display = 'block';
      yLine.style.left = `${targetCanvas.offsetLeft}px`;
      yLine.style.top = `${targetCanvas.offsetTop + (row + 0.5) / targetCanvas.height * targetCanvas.clientHeight}px`;
      yLine.style.width = `${targetCanvas.clientWidth}px`;
    });
  }

  clearInspection(frameIndex) {
    this.frameTiles?.[frameIndex]?.forEach(tile => {
      tile.querySelectorAll('.crosshair-x, .crosshair-y').forEach(line => { line.style.display = 'none'; });
    });
  }
}

customElements.define('rolling-da-metrics', RollingDaMetrics);
customElements.define('rolling-da-training-sample-reel', RollingDaTrainingSampleReel);
customElements.define('rolling-da-rollout-reel', RollingDaRolloutReel);
