class LearningRateFinderPlot extends HTMLElement {
  connectedCallback() {
    const source = document.getElementById(this.dataset.source);
    const plot = this.querySelector('.learning-rate-plot');
    if (!source || !plot || !window.Plotly) return;

    const results = JSON.parse(source.textContent);
    window.Plotly.newPlot(plot, [{
      type: 'scatter',
      mode: 'lines+markers',
      x: results.learning_rate,
      y: results.loss,
      line: {color: '#24647a', width: 2},
      marker: {color: '#bb4d2f', size: 6},
      hovertemplate: 'learning rate %{x:.4g}<br>loss %{y:.6g}<extra></extra>',
    }], {
      autosize: true,
      margin: {l: 62, r: 24, t: 20, b: 58},
      paper_bgcolor: '#faf9f5',
      plot_bgcolor: '#faf9f5',
      font: {color: '#61717c', family: 'system-ui, sans-serif', size: 12},
      hovermode: 'closest',
      showlegend: false,
      xaxis: {
        title: {text: 'learning rate'},
        type: 'log',
        gridcolor: '#d4cdbf',
        zeroline: false,
      },
      yaxis: {
        title: {text: 'loss'},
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
}

customElements.define('rolling-da-learning-rate-finder', LearningRateFinderPlot);
