'use strict';

const $ = selector => document.querySelector(selector);
const node = (tag, attrs, ...children) => {
  const item = document.createElement(tag);
  for (const [k,v] of Object.entries(attrs)) item.setAttribute(k, v);
  item.append(...children);
  return item;
};
const button = (label, action, attrs = {}) => {
  const b = node('button', { type:'button', ...attrs }, label);
  b.addEventListener('click', action);
  return b;
};
const link = (label, href) => node('a', {href, target:'_blank', rel:'noopener noreferrer'}, label + ' ↗');
const unique = values => [...new Set(values)];
const last = path => path.split('/').at(-1);
const labels = {
  learning_rate:'Learning rate', steps:'Checkpoint step', rollouts:'Rollouts/task',
  lora_rank:'LoRA rank', temperature:'Temperature', thinking_mode:'Thinking mode', grad_accum:'Gradient accumulation',
  microbatches:'Micro-batches / step', max_staleness:'Max staleness', lora_alpha:'LoRA alpha',
  lora_dropout:'LoRA dropout', tool_bonus:'Tool bonus weight', tool_budget:'Tool call budget',
  length_penalty:'Length penalty weight', length_budget:'Length budget', final_lr:'Final learning rate',
  iterations:'Iterations', epochs:'Epochs', max_tokens_per_call:'Max tokens / call',
  timeout_s:'Timeout (seconds)', tokens_per_microbatch:'Tokens / micro-batch', tokens_per_row:'Tokens / row',
  max_calls:'Max model calls', max_agent_steps:'Max agent steps', max_turns:'Max turns', top_p:'Top p',
  attempts_per_step:'Attempts / step', rows_per_step:'Packed rows / step', kl_coefficient:'KL coefficient',
  warmup_steps:'Warmup steps', groups_per_step:'Groups / step', tasks_per_step:'Tasks / step',
  context_length:'Context length', batch_size:'Batch size', retry_probability:'Retry probability',
  weight_decay:'Weight decay',
};
const families = {
  'Optimization':['learning_rate','steps','grad_accum','microbatches'],
  'Sampling':['rollouts','temperature','thinking_mode','max_staleness','max_calls','max_tokens_per_call'],
  'LoRA':['lora_rank','lora_alpha','lora_dropout'],
  'Reward shaping':['tool_bonus','tool_budget','length_penalty','length_budget'],
};
const icons = {
  'Qwen':'hf-Qwen.webp', 'thinkingmachines':'hf-thinkingmachines.webp', 'LiquidAI':'hf-LiquidAI.webp',
  'google':'hf-google.webp', 'webAI-Official':'hf-webAI-Official.webp', 'Nanbeige':'hf-Nanbeige.webp',
  'Codex':'hf-openai.webp', 'Claude Code':'hf-Anthropic.webp', 'dsh':'hf-deepseek-ai.webp',
  'Oh My Pi':'official-omp.svg', 'Pi':'official-pi.svg', 'Hermes':'official-hermes.png', 'OpenCode':'official-opencode.png',
  'TRL':'official-trl.webp', 'SkyRL':'official-skyrl.png', 'Tinker':'official-tinker.svg',
  'PyTorch':'official-pytorch.webp', 'Halo':'official-halo.png',
};
const identity = name => {
  const icon = icons[name.split('/')[0]];
  return node('span', {class:'identity'},
    icon ? node('img', {alt:'', src:window.recipeIcons?.[icon] || 'icons/' + icon, class:icon.startsWith('official') ? 'product' : ''})
         : node('span', {class:'placeholder','aria-hidden':true}, name[0]),
    last(name));
};
function format(field, value) {
  if (value == null) return '—';
  if (field === 'thinking_mode') return value;
  if (['learning_rate','final_lr'].includes(field)) return value.toExponential();
  if (field === 'temperature' && Number.isInteger(value)) return value.toFixed(1);
  return value.toLocaleString('en-US', {maximumFractionDigits:8});
}
const defaultColumns = ['learning_rate','steps','rollouts','temperature','thinking_mode','lora_rank','lora_alpha'];
const shortLabels = {steps:'Step', rollouts:'Rollouts / task', lora_rank:'Rank', lora_alpha:'Alpha', temperature:'Temp.'};
const fields = Object.values(families).flat();
const columnLabel = key => shortLabels[key] || labels[key];
const filters = {base:'', harness:'', library:'all', minSize:0, maxSize:Infinity};
const sizeLabel = total => (total / 1e9).toFixed(1).replace(/\.0$/, '') + 'B';
const sizeDescription = total => total.toLocaleString('en-US') + ' base model parameters';
const sizeFiltered = () => filters.minSize > 0 || filters.maxSize < Infinity;
const thinkingLevels = ['none','low','medium','high','xhigh'];
const fieldValue = (r, field) => r[field] ?? r.parameters[field];
let recipes, selection, sortBy;
let visible = new Set(defaultColumns);
let ascending = true;
let family = 'Optimization';
const launchLabel = 'Launch Job';

// All cells use the same reference population, even after the list is filtered.
const frequencies = new Map();
function countSettings() {
  for (const field of fields) {
    const counts = new Map();
    for (const {parameters} of recipes) {
      const value = parameters[field];
      if (value != null) counts.set(value, (counts.get(value) || 0) + 1);
    }
    frequencies.set(field, counts);
  }
}

function bindSwitch(control, select) {
  const options = [...control.children];
  control.onclick = e => {
    const key = e.target.dataset.key;
    if (!key) return;
    for (const option of options) option.setAttribute('aria-pressed', option.dataset.key === key);
    select(key);
  };
  control.onkeydown = e => {
    const i = options.indexOf(e.target);
    const next = {ArrowLeft:i-1, ArrowRight:i+1, Home:0, End:options.length-1}[e.key];
    if (next == null) return;
    e.preventDefault();
    const target = options[(next + options.length) % options.length];
    target.focus();
    target.click();
  };
}

function matches(r, except) {
  return (!selection || r.parameters[selection.field] === selection.value)
    && r.size >= filters.minSize && r.size <= filters.maxSize
    && (except === 'library' || filters.library === 'all' || r.library === filters.library)
    && (except === 'base' || !filters.base || r.base === filters.base)
    && (except === 'harness' || !filters.harness || r.harness === filters.harness);
}

function closeMenu(menu) {
  menu.open = false;
  menu.querySelector('summary').focus({preventScroll:true});
}

function bindMenus() {
  for (const menu of document.querySelectorAll('.menu')) {
    menu.addEventListener('keydown', e => {
      if (e.key === 'Escape') closeMenu(menu);
    });
    menu.addEventListener('focusout', e => {
      if (e.relatedTarget && !menu.contains(e.relatedTarget)) menu.open = false;
    });
  }
  document.addEventListener('click', e => {
    for (const menu of document.querySelectorAll('.menu[open]')) {
      if (!menu.contains(e.target)) menu.open = false;
    }
  });
}

function setupFilter(field, label, all, sizes) {
  const menu = $('#' + field + '-filter');
  const summary = menu.querySelector('summary');
  const choices = menu.querySelector('.options');
  const names = unique(recipes.map(r => r[field])).sort((a,b) => last(a).localeCompare(last(b)));
  for (const value of ['', ...names]) {
    const option = button(value ? identity(value) : all, () => {
      filters[field] = value;
      closeMenu(menu);
      renderList();
    }, {'data-value':value, 'aria-controls':'list'});
    if (sizes && value) {
      const {parameters} = sizes[value];
      option.append(node('span', {class:'option-size', title:sizeDescription(parameters)}, sizeLabel(parameters)));
    }
    option.append(node('small',{}));
    choices.append(option);
  }
  choices.onkeydown = e => {
    const options = [...choices.children];
    const i = options.indexOf(e.target);
    const next = {ArrowUp:i-1, ArrowDown:i+1, Home:0, End:options.length-1}[e.key];
    if (next == null) return;
    e.preventDefault();
    options[(next + options.length) % options.length].focus();
  };
  summary.onkeydown = e => {
    if (e.key !== 'ArrowDown') return;
    e.preventDefault();
    menu.open = true;
    choices.querySelector('[aria-pressed=true]').focus();
  };
  return () => {
    const active = filters[field];
    summary.replaceChildren(active ? identity(active) : all);
    summary.setAttribute('aria-label', label + ', ' + (active || all));
    menu.classList.toggle('selected', !!active);
    const available = recipes.filter(r => matches(r,field));
    for (const option of choices.children) {
      const value = option.dataset.value;
      option.setAttribute('aria-pressed', value === active);
      option.querySelector('small').textContent = available.filter(r => !value || r[field] === value).length;
    }
  };
}

function setupSizeFilter() {
  const sizes = unique(recipes.map(r => r.size)).sort((a,b) => a-b);
  const end = sizes.length - 1;
  const low = $('#size-min'), high = $('#size-max'), slider = $('.size-slider');
  const reset = $('#reset-size');
  low.max = high.max = end;
  $('#size-filter').hidden = !end;
  function change(input) {
    const position = input.valueAsNumber;
    if (input === low) filters.minSize = position === 0 ? 0 : Math.min(sizes[position], filters.maxSize);
    else filters.maxSize = position === end ? Infinity : Math.max(sizes[position], filters.minSize);
    renderList();
  }
  for (const input of [low,high]) input.oninput = () => change(input);
  // The thumb hit areas stay separate even when both bounds select one model.
  slider.onpointerdown = event => {
    if (event.target !== slider || event.button !== 0) return;
    const bounds = slider.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const thumb = parseFloat(getComputedStyle(slider).getPropertyValue('--thumb'));
    const travel = bounds.width - 2 * thumb;
    const middle = (low.valueAsNumber + high.valueAsNumber) / 2;
    const input = (x - thumb) * end / travel < middle ? low : high;
    const start = input === low ? thumb / 2 : 1.5 * thumb;
    input.focus({preventScroll:true});
    input.value = Math.round((x - start) * end / travel);
    change(input);
  };
  reset.onclick = () => {
    filters.minSize = 0;
    filters.maxSize = Infinity;
    renderList();
    low.focus({preventScroll:true});
  };
  return () => {
    low.value = filters.minSize ? sizes.indexOf(filters.minSize) : 0;
    high.value = filters.maxSize < Infinity ? sizes.indexOf(filters.maxSize) : end;
    const min = sizes[low.value], max = sizes[high.value];
    low.setAttribute('aria-valuetext', sizeDescription(min));
    high.setAttribute('aria-valuetext', sizeDescription(max));
    slider.style.setProperty('--from', low.value / (end || 1));
    slider.style.setProperty('--to', high.value / (end || 1));
    $('#size-summary').textContent = min === max ? sizeLabel(min) : sizeLabel(min) + ' – ' + sizeLabel(max);
    reset.hidden = !sizeFiltered();
  };
}

function renderSettings() {
  const settings = $('#settings');
  settings.replaceChildren(...families[family].map(field => {
    const input = node('input', {type:'checkbox', value:field, 'aria-controls':'list'});
    input.onchange = () => {
      if (input.checked) visible.add(field);
      else visible.delete(field);
      refreshColumns();
    };
    return node('label',{},input,labels[field]);
  }));
  updateCheckboxes();
}

function updateCheckboxes() {
  for (const input of document.querySelectorAll('#settings input')) {
    input.checked = visible.has(input.value);
    input.disabled = input.checked && visible.size === 1;
  }
}

function refreshColumns() {
  if (selection && !visible.has(selection.field)) selection = null;
  if (fields.includes(sortBy) && !visible.has(sortBy)) sortBy = null;
  updateCheckboxes();
  renderList();
}

function pick(field, value) {
  selection = selection?.field === field && selection.value === value ? null : {field, value};
  renderList();
  const focus = selection ? $('#clear') : $('#base-filter summary');
  focus.focus({preventScroll:true});
  if ($('#results').getBoundingClientRect().top < 0) $('#results').scrollIntoView({block:'start'});
}

function settingCell(field, value) {
  const cell = node('td', {'data-field':field, 'data-label':columnLabel(field)});
  if (value == null) {
    cell.append(node('span', {class:'missing', 'aria-label':'Unreported', title:'Unreported'}, '—'));
    return cell;
  }
  const count = frequencies.get(field).get(value);
  const fraction = (count - 1) / Math.max(1, recipes.length - 1);
  const active = selection?.field === field && selection.value === value;
  const desc = labels[field] + ' ' + format(field,value) + ' · ' + count + ' of ' + recipes.length + ' runs';
  const action = active ? 'Remove this filter' : 'Filter by this value';
  const heat = button(format(field,value), () => pick(field,value), {
    class:'setting', 'data-heat':count, 'aria-pressed':active,
    style:'--share:' + fraction * 100 + '%;color:' + (fraction >= 0.715 ? 'white' : '#030706'),
    'aria-label':desc + '. ' + action, title:desc + '. ' + action,
  });
  cell.append(heat);
  return cell;
}

function resetFilters() {
  filters.base = filters.harness = '';
  filters.minSize = 0;
  filters.maxSize = Infinity;
  $('#frameworks [data-key="all"]').click();
  $('#base-filter summary').focus({preventScroll:true});
}

const updateFilters = [];
function renderList() {
  for (const update of updateFilters) update();
  const shown = recipes.filter(r => matches(r));
  if (sortBy) {
    shown.sort((a,b) => {
      const x = fieldValue(a,sortBy), y = fieldValue(b,sortBy);
      if (x == null || y == null) return (x == null) - (y == null);
      const direction = ascending ? 1 : -1;
      if (sortBy === 'thinking_mode') {
        const left = thinkingLevels.indexOf(x), right = thinkingLevels.indexOf(y);
        if (left !== -1 && right !== -1) return direction * (left - right);
        if (left !== right) return left === -1 ? 1 : -1;
      }
      return direction * (typeof x === 'number' ? x - y : x.localeCompare(y));
    });
  }
  $('#clear').hidden = !selection;
  $('#clear').textContent = selection ? labels[selection.field] + ' ' + format(selection.field,selection.value) + '  ×' : '';
  $('#reset').hidden = !(filters.base || filters.harness || sizeFiltered() || filters.library !== 'all');
  $('#total').textContent = shown.length;
  $('#unit').textContent = shown.length === 1 ? 'run' : 'runs';
  $('#empty').hidden = !!shown.length;
  if (!shown.length) {
    const onlyFramework = recipes.some(r => matches(r,'library'));
    $('#empty button').textContent = onlyFramework ? 'Show all frameworks'
      : selection ? 'Show all runs with this value' : 'Show all runs';
    $('#empty button').onclick = onlyFramework ? () => {
      const all = $('#frameworks [data-key="all"]');
      all.click();
      all.focus({preventScroll:true});
    } : resetFilters;
  }
  $('.list').hidden = !shown.length;
  const columns = fields.filter(key => visible.has(key));
  // On phones, finish a three-column grid with pairs instead of a single orphan.
  $('#list').dataset.tail = columns.length % 3;
  const header = node('tr',{});
  const listCols = {repo:'Adapter', size:'Size', harness:'Harness', library:'Library'};
  for (const key of columns) listCols[key] = columnLabel(key);
  for (const [key,label] of Object.entries(listCols)) {
    const active = sortBy === key;
    const b = button(label + (active ? (ascending ? ' ↑' : ' ↓') : ''), () => {
      ascending = active ? !ascending : true;
      sortBy = key;
      renderList();
      $('[data-sort="' + key + '"]').focus({preventScroll:true});
    }, {'data-sort':key, title:key === 'size' ? 'Sort by total base model parameters' : 'Sort by ' + label});
    header.append(node('th', {scope:'col','data-field':key,'aria-sort':active ? (ascending ? 'ascending':'descending') : 'none'}, b));
  }
  header.append(node('th',{}));
  $('#list thead').replaceChildren(header);
  $('#list tbody').replaceChildren(...shown.map(r => {
    const [publisher, model] = r.repo.split('/');
    const open = button(model, () => showRecipe(r), {class:'recipe-name', 'aria-label':'Open run for ' + r.repo});
    const library = node('td', {'data-field':'library', 'data-library':r.library || ''}, r.library ? identity(r.library) : '—');
    if (r.launcher) {
      library.append(button(launchLabel, () => showRecipe(r, true), {
        class:'launch-job', 'aria-haspopup':'dialog', 'aria-label':launchLabel + ' for ' + r.repo,
      }));
    }
    const row = node('tr', {},
      node('td', {}, open, node('small',{},publisher)),
      node('td', {'data-field':'size', title:sizeDescription(r.size), 'aria-label':sizeDescription(r.size)}, sizeLabel(r.size)),
      node('td', {'data-field':'harness'}, identity(r.harness)),
      library);
    for (const key of columns) row.append(settingCell(key,r.parameters[key]));
    row.append(node('td', {'aria-hidden':true}, '→'));
    row.onclick = e => { if (!e.target.closest('button')) open.click(); };
    return row;
  }));
}

function modal(title, ...nodes) {
  $('#content').replaceChildren(node('h2',{id:'detail-title'},title), ...nodes);
  $('#details').showModal();
  $('#details').scrollTop = 0;
}
function copyCommand(text) {
  const label = 'Copy command';
  const b = button(label, async () => {
    try {
      await navigator.clipboard.writeText(text);
      b.textContent = 'Copied';
      setTimeout(() => { b.textContent = label; }, 1800);
    } catch {
      const field = node('textarea', {'aria-label':'Select and copy',readonly:''},text);
      b.after(field);
      field.select();
      field.onblur = () => field.remove();
    }
  }, {class:'outline'});
  return b;
}
function launcherPanel({preset,revision,url,line}, expanded) {
  const command = 'hf download trl-lib/trl-recipes --type space \\\n' +
    '  --revision ' + revision + ' \\\n' +
    "  --include 'recipes/harness-adapters/Inkling-2-Mini/*' \\\n" +
    "  --include 'recipes/harness-adapters/scripts/*.py' \\\n" +
    "  --include 'recipes/harness-adapters/Qwen3.8-Flash-Next/make_launcher_fsdp.py' \\\n" +
    '  --local-dir trl-recipes && \\\n' +
    'cd trl-recipes/recipes/harness-adapters/Inkling-2-Mini && \\\n' +
    'BUCKET="' + '$' + '{BUCKET:?Set BUCKET to your username/bucket}" PRESET=' + preset + ' bash train_hf_jobs.sh';
  return node('details', {class:'launcher', ...(expanded ? {open:''} : {})},
    node('summary',{},launchLabel,node('code',{},preset)),
    node('p',{},'Running this command submits a paid HF Job and uses HF Sandboxes. The preset requests 4 B200s. The original run used 4 B300s.'),
    node('p',{},'The ',link('authors',url.replace('train_hf_jobs.sh','README.md')+'#L42'),' say these presets have not been run as written on Jobs. Environment variables can override the preset.'),
    node('p',{},'Review the ',link('launcher', url + '#L' + line),' and ',
      link('training config',url.replace('train_hf_jobs.sh','recipe.yaml')),
      ' first. Use a fresh directory, a configured HF CLI, an exported HF_TOKEN and a dedicated output bucket. Set BUCKET to username/bucket.'),
    node('pre',{class:'command'},command),
    copyCommand(command));
}

const sourceLabels = {
  'README.md':'README.md',
  'TRAINING_NOTES.md':'Training notes',
  'adapter_config.json':'Adapter config',
  'training_config.json':'Training config',
};
function cite(r, ref) {
  const {file,line,text,default_source} = ref;
  return node('div',{class:'quote'},node('pre',{},text),
    link((sourceLabels[last(file)] || file) + ' · line ' + line, r.sources[file].url + '#L' + line),
    ...(default_source ? [node('pre',{},default_source.text),
      link('Released preset · line ' + default_source.line, r.launcher.url + '#L' + default_source.line)] : []),
    ...(ref.also_matched_by ? [node('span',{class:'matched'},'Also found by Qwen3 4B')] : []));
}
function showRecipe(r, expandLauncher = false) {
  const title = node('div',{class:'meta'},identity(r.harness), r.method + (r.library ? ' · ' + r.library : ''));
  const evidence = node('div',{class:'fields'});
  const order = Object.keys(labels).filter(k => r.parameters[k] != null);
  for (const field of order) {
    const ref = r.evidence[field];
    const summary = node('summary',{},labels[field],node('code',{},format(field,r.parameters[field])));
    const item = node('details',{},summary,cite(r,ref));
    if (field === selection?.field) {
      item.open = true;
      evidence.prepend(item);
    } else {
      evidence.append(item);
    }
  }
  const modules = Array.isArray(r.target_modules) ? r.target_modules.join(', ') : r.target_modules;
  evidence.append(node('details',{},node('summary',{},'Target modules'),node('div',{class:'quote'},
    node('pre',{},modules),link(sourceLabels['adapter_config.json'],r.sources[r.config].url))));
  const context = node('div',{class:'fields'});
  for (const [title,ref] of Object.entries(r.context)) {
    context.append(node('details',{},node('summary',{},title),cite(r,ref)));
  }
  const datasets = node('p',{},'Data · ');
  for (const [i,url] of r.dataset_links.entries()) {
    if (i) datasets.append(', ');
    datasets.append(link(last(url),url));
  }
  modal(last(r.repo),
    node('div',{class:'publisher'},r.repo.split('/')[0] + ' · ' + r.revision.slice(0,8)),
    title, node('p',{},'Base model · ',link(r.base,'https://huggingface.co/' + r.base)),
    node('p',{class:'model-size'},'Base size · ',link(sizeDescription(r.size),r.sizeUrl),
      node('br',{}),'The stored total includes embeddings and any inactive experts.'),
    ...(r.dataset_links.length ? [datasets] : []),
    ...(r.note ? [node('p',{class:'note'},r.note)] : []),
    ...(r.launcher ? [launcherPanel(r.launcher, expandLauncher)] : []),
    node('h3',{},'Training parameters'),node('p',{},'Expand a setting to see the original source line.'),evidence,
    node('h3',{},'Training context'),context);
}

function start(data) {
  recipes = data.recipes.filter(r => r.method === 'GRPO' || r.method === 'Async GRPO').map(r => {
    const {parameters, url} = data.model_sizes[r.base];
    return {...r, size:parameters, sizeUrl:url};
  });
  $('#stamp').textContent = 'Curated snapshot · ' + new Date(data.inventory_date).toLocaleDateString('en-GB', {day:'numeric', month:'long',year:'numeric',timeZone:'UTC'});
  $('#inventory').href = data.inventory;
  countSettings();
  // Sticky headings can follow page scroll whenever the table fits its container.
  const list = $('.list'), table = $('#list');
  const size = new ResizeObserver(() => list.classList.toggle('fits', table.offsetWidth <= list.clientWidth));
  size.observe(list);
  size.observe(table);
  bindMenus();
  updateFilters.push(setupFilter('base','Base model','All base models',data.model_sizes),
    setupFilter('harness','Harness','All harnesses'), setupSizeFilter());
  $('#family').replaceChildren(...Object.keys(families).map(key =>
    node('button', {type:'button', 'data-key':key, 'aria-pressed':key === family}, key)));
  bindSwitch($('#family'), key => { family = key; renderSettings(); });
  renderSettings();
  $('#defaults').onclick = () => { visible = new Set(defaultColumns); refreshColumns(); };
  $('#done').onclick = () => closeMenu($('#columns'));
  for (const name of unique(recipes.map(r => r.library).filter(Boolean))) {
    $('#frameworks').append(node('button', {
      type:'button', 'data-key':name, 'aria-pressed':false, 'aria-controls':'list',
    }, name));
  }
  bindSwitch($('#frameworks'), key => { filters.library = key; renderList(); });
  $('#clear').onclick = () => {
    selection = null;
    renderList();
    $('#base-filter summary').focus({preventScroll:true});
  };
  $('#reset').onclick = () => {
    selection = null;
    resetFilters();
  };
  $('#details').onclick = e => {
    if (e.target !== $('#details')) return;
    const rect = $('#details').getBoundingClientRect();
    if (e.clientX < rect.left || e.clientY < rect.top || e.clientY > rect.bottom) $('#details').close();
  };
  renderList();
  $('#loading').hidden = true;
  $('#explorer').hidden = false;
}

async function load() {
  if (window.recipeSnapshot) return window.recipeSnapshot;
  const result = await fetch('recipes.json');
  if (!result.ok) throw Error('Could not load snapshot');
  return result.json();
}
load().then(start).catch(error => {
  console.error(error);
  $('#loading').textContent = 'Could not load the training runs. Please reload this page.';
});
