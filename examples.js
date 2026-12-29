(() => {
  'use strict';
  const one = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const toggle = one('#toggle');
  const source = one('#source');
  const mobile = matchMedia('(max-width:640px)');
  let originalSlot;

  function placeControls() {
    const slot = one('.mobile-control');
    if (slot.firstChild) originalSlot.append(slot.firstChild);
    const activeFigure = one('figure:not([hidden])');
    const control = activeFigure.querySelector('label') || one('.preview:not([hidden]) a');
    if (mobile.matches) {
      originalSlot = control.parentElement;
      slot.append(control);
    }
  }
  mobile.addEventListener('change', placeControls);

  function route() {
    const figure = all('figure').find(s => s.id === location.hash.slice(1)) || one('#augmentation');
    all('.preview').forEach(p => p.hidden = p.dataset.preview !== figure.id);
    all('figure').forEach(s => s.hidden = s !== figure);
    all('[data-example]').forEach(s => s.hidden = s.dataset.example !== figure.id);
    all('.choices a').forEach(a => {
      if (a.hash.slice(1) === figure.id) a.setAttribute('aria-current','true');
      else a.removeAttribute('aria-current');
    });
    placeControls();
  }

  function showCode(open) {
    toggle.setAttribute('aria-expanded',String(open));
    toggle.querySelector('span').textContent = open ? 'Hide code' : 'Show code';
    source.hidden = !open;
    if (open) {
      // Keep the bottom of the example visible beside the start of its code.
      const preview = Math.min(innerHeight * 0.6, 380);
      const delta = source.getBoundingClientRect().top - (innerHeight - preview);
      if (delta > 0) window.scrollBy(0, delta);
    }
  }

  toggle.onclick = () => {
    showCode(source.hidden);
    if (!source.hidden) {
      source.tabIndex = -1;
      source.focus({preventScroll:true});
    }
  };
  const filterPreview = one('[data-preview="filters"] code');
  const pythonLine = filterPreview.textContent;
  all('.languages button').forEach(button => button.onclick = () => {
    for (const option of all('.languages button')) {
      option.setAttribute('aria-pressed',String(option === button));
      document.getElementById(option.getAttribute('aria-controls')).hidden = option !== button;
    }
    filterPreview.textContent = one('#rs-filter').hidden ? pythonLine : 'sobel(&rgb, &mut edges, 3)?;';
    highlight(filterPreview);
  });
  all('.close').forEach(b => b.onclick = () => {
    showCode(false);
    toggle.focus();
    one('.toolbar').scrollIntoView({block:'start'});
  });
  all('figure input').forEach(control => {
    const fig = control.closest('figure');
    const update = () => fig.classList.toggle('checked',control.checked);
    control.onchange = update;
    update();
  });

  // Keep example links shareable without jumping to the image below its controls.
  all('.choices a').forEach(link => link.addEventListener('click',event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button) return;
    event.preventDefault();
    if (location.hash !== link.hash) history.pushState(null,'',link.hash);
    route();
  }));
  addEventListener('hashchange',route);
  route();
  // A native fragment jump puts the controls just above the viewport.
  addEventListener('load', () => {
    if (all('.choices a').some(a => a.hash === location.hash)) window.scrollTo(0,0);
  });

  all('.copy').forEach(button => {
    const original = button.textContent;
    let timer;
    button.onclick = async () => {
      const node = button.closest('.install,.row').querySelector('code') ||
        button.closest('.well').querySelector('pre code');
      let copied = false;
      try {
        await navigator.clipboard.writeText(node.textContent);
        copied = true;
      } catch {
        const selection = getSelection(), range = document.createRange();
        range.selectNodeContents(node);
        selection.removeAllRanges();
        selection.addRange(range);
        try { copied = document.execCommand('copy'); } catch {}
        if (copied) selection.removeAllRanges();
      }
      clearTimeout(timer);
      button.dataset.state = copied ? 'ok' : 'selected';
      button.textContent = copied ? 'Copied' : 'Ctrl+C';
      if (!copied && /Mac|iPhone|iPad/.test(navigator.platform)) button.textContent = '⌘C';
      one('#feedback').textContent = copied ? 'Copied to clipboard' : 'Text selected. Copy it manually.';
      timer = setTimeout(() => {
        button.textContent = original;
        delete button.dataset.state;
        one('#feedback').textContent = '';
      },1800);
    };
  });

  // Color tokens without modifying the source copied from the page.
  function highlight(block) {
    const pattern = /#[^\n]*|"[^"\n]*"|\b(?:from|import|as|for|in|def|return|with|True|False|use|fn|let|mut|dyn)\b|\b[A-Za-z_]\w*(?=\()/g;
    const text = block.textContent;
    let start = 0;
    block.replaceChildren();
    for (const match of text.matchAll(pattern)) {
      const word = match[0], end = match.index + word.length;
      const token = document.createElement('span');
      token.className = word.startsWith('#') ? 'comment' : word.startsWith('"') ? 'str' : text[end] === '(' ? 'fn' : 'kw';
      token.textContent = word;
      block.append(text.slice(start,match.index),token);
      start = end;
    }
    block.append(text.slice(start));
  }
  all('pre code,.preview code').forEach(highlight);
})();
