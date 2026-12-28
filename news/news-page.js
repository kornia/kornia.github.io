// The complete archive is readable without JavaScript. Filter the existing rows in place.
(() => {
  const entries = Array.from(document.querySelectorAll('#news article'));
  const search = document.querySelector('#news-search');
  const projects = document.querySelector('#news-tags');
  const links = document.querySelectorAll('.feedways a');
  const tags = new Set(entries.flatMap(entry => entry.dataset.tags.split(' ')));
  for (const tag of tags) {
    if (tag && tag !== 'all') projects.add(new Option(tag, tag));
  }

  function render() {
    const kind = ['#articles', '#releases'].includes(location.hash) ? location.hash : '#all';
    const query = search.value.trim().toLowerCase();
    for (const link of links) {
      if (link.hash === kind) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    for (const entry of entries) {
      const match = (kind === '#all' || kind === '#' + entry.dataset.kind) &&
        (!projects.value || entry.dataset.tags.split(' ').includes(projects.value)) &&
        (entry.textContent + ' ' + entry.dataset.tags).toLowerCase().includes(query);
      entry.hidden = !match;
    }
    document.querySelector('#news-empty').hidden = entries.some(entry => !entry.hidden);
  }

  for (const link of links) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button) return;
      event.preventDefault();
      if (location.hash !== link.hash) history.pushState(null, '', link.hash);
      render();
    });
  }
  window.addEventListener('hashchange', render);
  window.addEventListener('pageshow', render);
  search.addEventListener('input', render);
  projects.addEventListener('change', render);
  document.querySelector('#archive-tools').hidden = false;
  render();
})();
