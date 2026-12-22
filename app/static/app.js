const API = '/api/v1';

const state = {
  token: localStorage.getItem('prism_token'),
  user: null,
  documents: [],
  chats: [],
  chat: null,
  messages: [],
  register: false,
  scopedDocIds: [],
  selectedLibraryIds: new Set(),
  activeLibraryDocId: null,
  streaming: false,
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  if (!(options.body instanceof FormData) && options.body && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const r = await fetch(API + path, { ...options, headers });
  if (r.status === 204) return null;
  const data = await r.json().catch(() => ({ detail: r.statusText }));
  if (!r.ok) {
    if (r.status === 401 && path !== '/auth/login') {
      signOut(false);
    }
    throw new Error(data.detail || 'Something went wrong');
  }
  return data;
}

function toast(text) {
  const el = document.createElement('div');
  el.className = 'toast';
  el.textContent = text;
  $('#toastStack').append(el);
  setTimeout(() => el.remove(), 3600);
}

function escapeHtml(v = '') {
  const d = document.createElement('div');
  d.textContent = String(v);
  return d.innerHTML;
}

function formatBytes(bytes = 0) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatInline(text) {
  let s = escapeHtml(text);
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  s = s.replace(/\[(\d+)\]/g, '<button type="button" class="cite-badge" data-cite="$1">[$1]</button>');
  return s;
}

function renderMarkdown(raw = '') {
  const blocks = [];
  const src = String(raw).replace(/\r\n/g, '\n');
  const codeFenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;

  while ((match = codeFenceRe.exec(src)) !== null) {
    if (match.index > lastIndex) {
      blocks.push({ type: 'text', value: src.slice(lastIndex, match.index) });
    }
    blocks.push({ type: 'code', lang: match[1] || 'code', value: match[2] });
    lastIndex = codeFenceRe.lastIndex;
  }
  if (lastIndex < src.length) {
    blocks.push({ type: 'text', value: src.slice(lastIndex) });
  }

  const htmlParts = blocks.map((block) => {
    if (block.type === 'code') {
      const codeEsc = escapeHtml(block.value.trimEnd());
      return `<div class="code-block"><div class="code-head"><span>${escapeHtml(block.lang)}</span><button type="button" class="code-copy">Copy</button></div><pre><code>${codeEsc}</code></pre></div>`;
    }
    return renderTextMarkdown(block.value);
  });

  return `<div class="md-content">${htmlParts.join('')}</div>`;
}

function renderTextMarkdown(text) {
  const lines = text.split('\n');
  const out = [];
  let inUl = false;
  let inOl = false;
  let tableRows = [];

  const flushLists = () => {
    if (inUl) { out.push('</ul>'); inUl = false; }
    if (inOl) { out.push('</ol>'); inOl = false; }
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const rows = tableRows.filter((r) => !/^\|?[\s:-]+\|/.test(r.trim()));
    if (!rows.length) { tableRows = []; return; }
    const parseCells = (row) => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
    const headerCells = parseCells(rows[0]);
    const bodyRows = rows.slice(1).map(parseCells);
    let html = '<table><thead><tr>' + headerCells.map((c) => `<th>${formatInline(c)}</th>`).join('') + '</tr></thead>';
    if (bodyRows.length) {
      html += '<tbody>' + bodyRows.map((r) => '<tr>' + r.map((c) => `<td>${formatInline(c)}</td>`).join('') + '</tr>').join('') + '</tbody>';
    }
    html += '</table>';
    out.push(html);
    tableRows = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('|') && trimmed.includes('|', 1)) {
      flushLists();
      tableRows.push(trimmed);
      continue;
    }
    flushTable();

    if (!trimmed) {
      flushLists();
      continue;
    }

    const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushLists();
      const lvl = heading[1].length;
      out.push(`<h${lvl}>${formatInline(heading[2])}</h${lvl}>`);
      continue;
    }

    if (trimmed.startsWith('> ')) {
      flushLists();
      out.push(`<blockquote>${formatInline(trimmed.slice(2))}</blockquote>`);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      if (inOl) { out.push('</ol>'); inOl = false; }
      if (!inUl) { out.push('<ul>'); inUl = true; }
      out.push(`<li>${formatInline(ulMatch[1])}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (inUl) { out.push('</ul>'); inUl = false; }
      if (!inOl) { out.push('<ol>'); inOl = true; }
      out.push(`<li>${formatInline(olMatch[1])}</li>`);
      continue;
    }

    flushLists();
    out.push(`<p>${formatInline(trimmed)}</p>`);
  }

  flushTable();
  flushLists();
  return out.join('');
}

function dateGroup(v) {
  const d = new Date(v);
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const target = new Date(d.getFullYear(), d.getMonth(), d.getDate());
  const diff = Math.floor((today - target) / 86400000);
  if (diff <= 0) return 'Today';
  if (diff === 1) return 'Yesterday';
  if (diff < 7) return 'Previous 7 Days';
  return 'Older';
}

// Auth
function setAuthMode(register) {
  state.register = register;
  $('#authEyebrow').textContent = register ? 'START YOUR WORKSPACE' : 'WELCOME BACK';
  $('#authTitle').textContent = register ? 'Create your account' : 'Sign in to your workspace';
  $('#authSubmit').innerHTML = register ? 'Create account <span>→</span>' : 'Continue <span>→</span>';
  $('#authSwitchText').textContent = register ? 'Already have an account?' : 'New to Prism?';
  $('#authSwitch').textContent = register ? 'Sign in' : 'Create an account';
  $('#fullNameGroup').classList.toggle('hidden', !register);
  $('#authError').textContent = '';
}

$('#authSwitch').onclick = () => setAuthMode(!state.register);

$('#togglePassword').onclick = () => {
  const inp = $('#password');
  const show = inp.type === 'password';
  inp.type = show ? 'text' : 'password';
  $('#togglePassword').textContent = show ? 'Hide' : 'Show';
};

$('#authForm').onsubmit = async (e) => {
  e.preventDefault();
  $('#authError').textContent = '';
  const email = $('#email').value.trim();
  const password = $('#password').value;
  const fullName = $('#fullName').value.trim();
  try {
    $('#authSubmit').disabled = true;
    if (state.register) {
      await api('/auth/register', {
        method: 'POST',
        body: JSON.stringify({ email, password, full_name: fullName || null }),
      });
    }
    const data = await api('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
    state.token = data.access_token;
    localStorage.setItem('prism_token', state.token);
    await boot();
  } catch (err) {
    $('#authError').textContent = err.message || 'Unable to sign in';
  } finally {
    $('#authSubmit').disabled = false;
  }
};

function signOut(notify = true) {
  localStorage.removeItem('prism_token');
  state.token = null;
  state.user = null;
  state.documents = [];
  state.chats = [];
  state.chat = null;
  state.messages = [];
  state.scopedDocIds = [];
  $('#workspace').classList.add('hidden');
  $('#authView').classList.remove('hidden');
  closeAllPopovers();
  if (notify) toast('Signed out');
}

async function boot() {
  try {
    state.user = await api('/auth/me');
    $('#authView').classList.add('hidden');
    $('#workspace').classList.remove('hidden');
    renderUserProfile();
    await refreshData();
  } catch {
    signOut(false);
  }
}

function renderUserProfile() {
  if (!state.user) return;
  const fallbackName = state.user.email.split('@')[0];
  const display = state.user.full_name || (fallbackName.charAt(0).toUpperCase() + fallbackName.slice(1));
  $('#profileName').textContent = display;
  $('#profileEmail').textContent = state.user.email;
  $('#avatar').textContent = display.charAt(0).toUpperCase();
}

async function refreshData() {
  const [docs, chats] = await Promise.all([api('/documents'), api('/chats')]);
  state.documents = docs;
  state.chats = chats;
  if (state.chat) {
    const updated = chats.find((c) => c.id === state.chat.id);
    if (updated) state.chat = updated;
  }
  const existingIds = new Set(docs.map((d) => d.id));
  state.scopedDocIds = state.scopedDocIds.filter((id) => existingIds.has(id));
  renderDocuments();
  renderChats($('#chatSearch').value);
  renderWelcomeStats();
  renderScopeUI();
}

function renderWelcomeStats() {
  $('#statDocs').textContent = state.documents.length;
  $('#statPages').textContent = state.documents.reduce((acc, d) => acc + (d.page_count || 0), 0);
  $('#statChats').textContent = state.chats.length;
}

function renderDocuments() {
  if (!state.documents.length) {
    $('#documentList').innerHTML = `
      <div class="document-item">
        <div class="pdf-icon">DOC</div>
        <div class="document-meta"><strong>No documents yet</strong><small>Upload PDF, DOCX, TXT, or MD</small></div>
      </div>`;
    return;
  }
  $('#documentList').innerHTML = state.documents.map((d) => {
    const extLabel = (d.file_type || '.pdf').replace('.', '').toUpperCase();
    return `
      <div class="document-item" data-inspect-doc="${d.id}" title="${escapeHtml(d.filename)}">
        <div class="pdf-icon">${escapeHtml(extLabel)}</div>
        <div class="document-meta">
          <strong>${escapeHtml(d.filename)}</strong>
          <small>● ${d.page_count || 0} pages · ${d.chunk_count || 0} chunks</small>
        </div>
        <button class="document-delete" data-delete-doc="${d.id}" title="Delete">×</button>
      </div>`;
  }).join('');

  $$('[data-inspect-doc]').forEach((el) => {
    el.onclick = () => openLibraryModal(el.dataset.inspectDoc);
  });

  $$('[data-delete-doc]').forEach((b) => {
    b.onclick = async (e) => {
      e.stopPropagation();
      if (!confirm('Delete this document and remove its embeddings from the knowledge base?')) return;
      try {
        await api('/documents/' + b.dataset.deleteDoc, { method: 'DELETE' });
        await refreshData();
        toast('Document deleted');
      } catch (err) {
        toast(err.message);
      }
    };
  });
}

function renderChats(filter = '') {
  const groups = {};
  const q = filter.toLowerCase().trim();
  state.chats
    .filter((c) => c.title.toLowerCase().includes(q))
    .forEach((c) => {
      const g = dateGroup(c.created_at);
      (groups[g] || (groups[g] = [])).push(c);
    });

  const order = ['Today', 'Yesterday', 'Previous 7 Days', 'Older'];
  $('#history').innerHTML = order
    .filter((g) => groups[g])
    .map((g) => `
      <div class="history-group">
        <div class="history-label">${g}</div>
        ${groups[g].map((c) => `
          <div class="history-row ${state.chat && state.chat.id === c.id ? 'active' : ''}">
            <button class="history-item" data-chat="${c.id}" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</button>
            <button class="history-delete" data-del-chat="${c.id}" title="Delete conversation">×</button>
          </div>
        `).join('')}
      </div>`)
    .join('');

  $$('[data-chat]').forEach((b) => {
    b.onclick = () => {
      const target = state.chats.find((c) => c.id === b.dataset.chat);
      if (target) openChat(target);
      $('#workspace').classList.remove('mobile-open');
    };
  });

  $$('[data-del-chat]').forEach((b) => {
    b.onclick = async (e) => {
      e.stopPropagation();
      await removeChat(b.dataset.delChat);
    };
  });
}

$('#chatSearch').oninput = (e) => renderChats(e.target.value);

async function removeChat(chatId) {
  if (!confirm('Delete this conversation?')) return;
  try {
    await api(`/chats/${chatId}`, { method: 'DELETE' });
    if (state.chat && state.chat.id === chatId) {
      resetToNewChat();
    }
    await refreshData();
    toast('Conversation deleted');
  } catch (err) {
    toast(err.message);
  }
}

async function openChat(chat) {
  state.chat = chat;
  state.messages = [];
  state.scopedDocIds = Array.isArray(chat.document_ids) ? [...chat.document_ids] : [];
  $('#chatTitle').textContent = chat.title;
  $('#welcome').classList.add('hidden');
  $('#messages').classList.remove('hidden');
  $('#messages').innerHTML = '';
  closeSources();
  renderChats($('#chatSearch').value);
  renderScopeUI();
  try {
    state.messages = await api(`/chats/${chat.id}/messages`);
    renderMessages();
  } catch (err) {
    toast(err.message);
  }
}

function resetToNewChat() {
  state.chat = null;
  state.messages = [];
  $('#chatTitle').textContent = 'New conversation';
  $('#messages').innerHTML = '';
  $('#messages').classList.add('hidden');
  $('#welcome').classList.remove('hidden');
  closeSources();
  renderChats($('#chatSearch').value);
  renderScopeUI();
  $('#questionInput').focus();
}

function renderScopeUI() {
  const count = state.scopedDocIds.length;
  const scopedNames = state.scopedDocIds
    .map((id) => state.documents.find((d) => d.id === id))
    .filter(Boolean);

  $('#scopeButtonLabel').textContent = count ? `${count} scoped` : 'All docs';
  $('#scopeButton').classList.toggle('scoped', count > 0);
  $('#chatStatus').textContent = count
    ? `Scoped to ${count} document${count > 1 ? 's' : ''} · Hybrid search`
    : `Grounded in ${state.documents.length} document${state.documents.length === 1 ? '' : 's'} · Hybrid search`;

  $('#scopeBar').classList.toggle('hidden', count === 0);
  $('#scopeChips').innerHTML = scopedNames
    .map((d) => `<span class="scope-chip">${escapeHtml(d.filename)}</span>`)
    .join('');
}

async function clearScope() {
  state.scopedDocIds = [];
  renderScopeUI();
  if (state.chat) {
    try {
      state.chat = await api(`/chats/${state.chat.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ document_ids: [] }),
      });
    } catch (err) {
      toast(err.message);
    }
  }
}

function renderMessages() {
  const el = $('#messages');
  el.innerHTML = state.messages.map((m, i) => messageHtml(m, i)).join('');
  el.scrollTop = el.scrollHeight;
  bindMessageActions();
}

function messageHtml(m, i) {
  if (m.role === 'user') {
    return `<div class="message user"><div class="message-body">${escapeHtml(m.content)}</div></div>`;
  }
  const sources = m.sources && m.sources.length
    ? `<div class="sources-row">${m.sources.map((s, j) => `
        <button type="button" class="source-chip" data-source-index="${i}:${j}">
          <strong>[${s.index || j + 1}]</strong>
          <span>${escapeHtml(s.filename)} · p.${s.page}</span>
        </button>`).join('')}</div>`
    : '';
  const upActive = m.feedback === 'up' ? 'active-up' : '';
  const downActive = m.feedback === 'down' ? 'active-down' : '';
  return `
    <div class="message assistant" data-msg-idx="${i}">
      <div class="assistant-avatar">P</div>
      <div class="message-body">
        <div>${renderMarkdown(m.content)}</div>
        <div class="answer-actions">
          <button type="button" data-copy="${i}" title="Copy response">⧉</button>
          <button type="button" data-regenerate title="Regenerate response">↻</button>
          <button type="button" class="${upActive}" data-feedback="${i}:up" title="Helpful">♡</button>
          <button type="button" class="${downActive}" data-feedback="${i}:down" title="Not helpful">♧</button>
        </div>
        ${sources}
      </div>
    </div>`;
}

function bindMessageActions() {
  $$('[data-copy]').forEach((b) => {
    b.onclick = () => {
      const m = state.messages[+b.dataset.copy];
      navigator.clipboard.writeText(m.content);
      toast('Response copied');
    };
  });

  $$('.code-copy').forEach((b) => {
    b.onclick = () => {
      const code = b.closest('.code-block')?.querySelector('code')?.textContent || '';
      navigator.clipboard.writeText(code);
      toast('Code copied');
    };
  });

  $$('[data-source-index]').forEach((b) => {
    b.onclick = () => {
      const [mi, si] = b.dataset.sourceIndex.split(':').map(Number);
      openSources(state.messages[mi].sources || [], si);
    };
  });

  $$('.cite-badge').forEach((b) => {
    b.onclick = () => {
      const msgEl = b.closest('.message.assistant');
      const mi = Number(msgEl?.dataset.msgIdx);
      const citeNum = Number(b.dataset.cite);
      const msg = state.messages[mi];
      if (msg && msg.sources && msg.sources.length) {
        const idx = msg.sources.findIndex((s, j) => (s.index || j + 1) === citeNum);
        openSources(msg.sources, idx >= 0 ? idx : 0);
      }
    };
  });

  $$('[data-regenerate]').forEach((b) => {
    b.onclick = () => {
      const last = [...state.messages].reverse().find((m) => m.role === 'user');
      if (last) {
        $('#questionInput').value = last.content;
        sendQuestion();
      }
    };
  });

  $$('[data-feedback]').forEach((b) => {
    b.onclick = async () => {
      const [miStr, val] = b.dataset.feedback.split(':');
      const msg = state.messages[Number(miStr)];
      if (!msg || !msg.id || !state.chat) return;
      const nextVal = msg.feedback === val ? null : val;
      try {
        const updated = await api(`/chats/${state.chat.id}/messages/${msg.id}/feedback`, {
          method: 'PATCH',
          body: JSON.stringify({ feedback: nextVal }),
        });
        msg.feedback = updated.feedback;
        renderMessages();
      } catch (err) {
        toast(err.message);
      }
    };
  });
}

function openSources(sources, activeIndex = 0) {
  $('#workspace').classList.add('sources-open');
  $('#sourceContent').innerHTML = sources.length
    ? sources.map((s, i) => `
        <article class="source-card ${i === activeIndex ? 'active' : ''}">
          <div class="source-card-top">
            <span class="source-number">${s.index || i + 1}</span>
            <div>
              <strong>${escapeHtml(s.filename)}</strong>
              <small>Page ${s.page}${s.section ? ' · ' + escapeHtml(s.section) : ''}</small>
            </div>
            ${s.score ? `<span class="source-score">${Math.round(s.score * 100)}% match</span>` : ''}
          </div>
          <p>${escapeHtml(s.excerpt || '')}</p>
        </article>`).join('')
    : '<p style="color:var(--muted);font-size:13px">No sources were returned for this response.</p>';
}

function closeSources() {
  $('#workspace').classList.remove('sources-open');
}

$('#closeSources').onclick = closeSources;

async function createChat(text) {
  const title = text.length > 44 ? text.slice(0, 44) + '...' : text;
  const chat = await api('/chats', {
    method: 'POST',
    body: JSON.stringify({ title, document_ids: state.scopedDocIds }),
  });
  state.chats.unshift(chat);
  state.chat = chat;
  $('#chatTitle').textContent = chat.title;
  renderChats($('#chatSearch').value);
  renderWelcomeStats();
}

async function sendQuestion() {
  const input = $('#questionInput');
  const text = input.value.trim();
  if (!text || state.streaming) return;

  try {
    if (!state.chat) {
      await createChat(text);
    }

    state.messages.push({ role: 'user', content: text });
    input.value = '';
    resizeComposer();
    $('#welcome').classList.add('hidden');
    $('#messages').classList.remove('hidden');
    renderMessages();

    const el = $('#messages');
    const streamMsgId = 'streamAssistantMsg';
    el.insertAdjacentHTML(
      'beforeend',
      `<div class="message assistant" id="${streamMsgId}">
        <div class="assistant-avatar">P</div>
        <div class="message-body">
          <div class="md-content" id="streamMarkdown"><div class="typing"><i></i><i></i><i></i></div></div>
        </div>
      </div>`
    );
    el.scrollTop = el.scrollHeight;

    state.streaming = true;
    $('#sendButton').disabled = true;

    const response = await fetch(`${API}/chats/${state.chat.id}/ask/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${state.token}`,
      },
      body: JSON.stringify({
        question: text,
        document_ids: state.scopedDocIds.length ? state.scopedDocIds : null,
        use_hybrid: $('#hybridToggle').checked,
      }),
    });

    if (!response.ok || !response.body) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || 'Streaming request failed');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let collectedText = '';
    let collectedSources = [];
    let finalMessageId = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split('\n\n');
      buffer = events.pop() || '';

      for (const rawEvent of events) {
        if (!rawEvent.trim()) continue;
        let evtName = 'message';
        let dataLine = '';
        for (const line of rawEvent.split('\n')) {
          if (line.startsWith('event:')) evtName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);

        if (evtName === 'sources') {
          collectedSources = payload.sources || [];
        } else if (evtName === 'token') {
          collectedText += payload.token || '';
          const target = $('#streamMarkdown');
          if (target) {
            target.innerHTML = renderMarkdown(collectedText) + '<span class="stream-cursor"></span>';
            el.scrollTop = el.scrollHeight;
          }
        } else if (evtName === 'done') {
          collectedText = payload.answer ?? collectedText;
          collectedSources = payload.sources ?? collectedSources;
          finalMessageId = payload.message_id || null;
        } else if (evtName === 'error') {
          throw new Error(payload.detail || 'AI provider error');
        }
      }
    }

    $(`#${streamMsgId}`)?.remove();
    state.messages.push({
      id: finalMessageId,
      role: 'assistant',
      content: collectedText,
      sources: collectedSources,
      feedback: null,
    });
    renderMessages();
    if (collectedSources.length) {
      openSources(collectedSources, 0);
    }
    await refreshData();
  } catch (err) {
    $('#streamAssistantMsg')?.remove();
    state.messages.pop();
    renderMessages();
    toast(err.message || 'Unable to send question');
  } finally {
    state.streaming = false;
    $('#sendButton').disabled = false;
  }
}

$('#composer').onsubmit = (e) => {
  e.preventDefault();
  sendQuestion();
};

$('#questionInput').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendQuestion();
  }
};

function resizeComposer() {
  const i = $('#questionInput');
  i.style.height = 'auto';
  i.style.height = Math.min(i.scrollHeight, 150) + 'px';
}

$('#questionInput').oninput = resizeComposer;

$$('[data-prompt]').forEach((b) => {
  b.onclick = () => {
    $('#questionInput').value = b.dataset.prompt;
    resizeComposer();
    sendQuestion();
  };
});

// Controls & Shortcuts
$('#newChat').onclick = resetToNewChat;
document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    if (!$('#workspace').classList.contains('hidden')) resetToNewChat();
  }
});

$('#sidebarToggle').onclick = () => $('#workspace').classList.toggle('sidebar-collapsed');
$('#mobileMenu').onclick = () => $('#workspace').classList.toggle('mobile-open');
$('#sidebarBackdrop').onclick = () => $('#workspace').classList.remove('mobile-open');

$('#documentsButton').onclick = () => {
  if ($('#workspace').classList.contains('sources-open')) {
    closeSources();
  } else {
    const lastWithSources = [...state.messages].reverse().find((m) => m.role === 'assistant' && m.sources?.length);
    openSources(lastWithSources?.sources || [], 0);
  }
};

// Popovers
function closeAllPopovers() {
  $('#profileMenu').classList.add('hidden');
  $('#chatMoreMenu').classList.add('hidden');
}

document.addEventListener('click', (e) => {
  if (!e.target.closest('.profile-wrap') && !e.target.closest('.more-wrap')) {
    closeAllPopovers();
  }
});

$('#profileButton').onclick = (e) => {
  e.stopPropagation();
  $('#chatMoreMenu').classList.add('hidden');
  $('#profileMenu').classList.toggle('hidden');
};

$('#moreButton').onclick = (e) => {
  e.stopPropagation();
  $('#profileMenu').classList.add('hidden');
  $('#chatMoreMenu').classList.toggle('hidden');
};

$('#logoutBtn').onclick = () => signOut(true);

$('#renameChatBtn').onclick = async () => {
  closeAllPopovers();
  if (!state.chat) return toast('Start or open a conversation first');
  const nextTitle = prompt('Conversation title:', state.chat.title);
  if (!nextTitle || !nextTitle.trim()) return;
  try {
    state.chat = await api(`/chats/${state.chat.id}`, {
      method: 'PATCH',
      body: JSON.stringify({ title: nextTitle.trim() }),
    });
    $('#chatTitle').textContent = state.chat.title;
    await refreshData();
    toast('Conversation renamed');
  } catch (err) {
    toast(err.message);
  }
};

$('#exportChatBtn').onclick = () => {
  closeAllPopovers();
  if (!state.messages.length) return toast('No messages to export');
  const lines = [`# ${state.chat?.title || 'Conversation'}\n`];
  for (const m of state.messages) {
    lines.push(`## ${m.role === 'user' ? 'User' : 'Prism AI'}\n\n${m.content}\n`);
    if (m.sources && m.sources.length) {
      lines.push('**Sources:**');
      m.sources.forEach((s, idx) => {
        lines.push(`- [${s.index || idx + 1}] ${s.filename} (Page ${s.page})`);
      });
      lines.push('');
    }
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${(state.chat?.title || 'conversation').replace(/[^a-z0-9_-]+/gi, '_')}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
};

$('#clearScopeBtn').onclick = () => { closeAllPopovers(); clearScope(); };
$('#clearScopeInline').onclick = clearScope;

$('#deleteChatBtn').onclick = () => {
  closeAllPopovers();
  if (!state.chat) return toast('No active conversation to delete');
  removeChat(state.chat.id);
};

// Profile Modal
$('#editProfileBtn').onclick = () => {
  closeAllPopovers();
  if (!state.user) return;
  $('#profileFormEmail').value = state.user.email;
  $('#profileFormName').value = state.user.full_name || '';
  $('#profileModal').classList.remove('hidden');
};
$('#closeProfileModal').onclick = () => $('#profileModal').classList.add('hidden');
$('#cancelProfileBtn').onclick = () => $('#profileModal').classList.add('hidden');

$('#profileForm').onsubmit = async (e) => {
  e.preventDefault();
  try {
    state.user = await api('/auth/me', {
      method: 'PATCH',
      body: JSON.stringify({ full_name: $('#profileFormName').value.trim() || null }),
    });
    renderUserProfile();
    $('#profileModal').classList.add('hidden');
    toast('Profile updated');
  } catch (err) {
    toast(err.message);
  }
};

// Theme Toggle
function syncThemeLabel() {
  const isDark = document.body.classList.contains('dark');
  $('#themeLabel').textContent = isDark ? 'Light mode' : 'Dark mode';
}
if (localStorage.getItem('prism_theme') === 'dark') {
  document.body.classList.add('dark');
}
syncThemeLabel();
$('#themeToggle').onclick = () => {
  document.body.classList.toggle('dark');
  localStorage.setItem('prism_theme', document.body.classList.contains('dark') ? 'dark' : 'light');
  syncThemeLabel();
};

// Upload
function triggerUpload() { $('#fileInput').click(); }
$('#attachButton').onclick = triggerUpload;
$('#sidebarUpload').onclick = triggerUpload;
$('#libraryUploadBtn').onclick = triggerUpload;

$('#fileInput').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  $('#uploadProgress').classList.remove('hidden');
  $('#uploadName').textContent = `Indexing ${file.name}...`;
  let p = 18;
  const timer = setInterval(() => {
    p = Math.min(p + 10, 90);
    $('#uploadBar').style.width = p + '%';
  }, 180);
  try {
    await api('/documents/upload', { method: 'POST', body: fd, headers: {} });
    clearInterval(timer);
    $('#uploadBar').style.width = '100%';
    await refreshData();
    if (!$('#libraryModal').classList.contains('hidden')) renderLibraryList();
    toast(`${file.name} indexed successfully`);
  } catch (err) {
    clearInterval(timer);
    toast(err.message);
  } finally {
    setTimeout(() => $('#uploadProgress').classList.add('hidden'), 650);
    e.target.value = '';
  }
};

const composer = $('#composer');
['dragenter', 'dragover'].forEach((n) => composer.addEventListener(n, (e) => {
  e.preventDefault();
  composer.style.borderColor = '#8b82df';
}));
['dragleave', 'drop'].forEach((n) => composer.addEventListener(n, (e) => {
  e.preventDefault();
  composer.style.borderColor = '';
}));
composer.ondrop = (e) => {
  const f = e.dataTransfer.files[0];
  if (f) {
    const dt = new DataTransfer();
    dt.items.add(f);
    $('#fileInput').files = dt.files;
    $('#fileInput').dispatchEvent(new Event('change'));
  }
};

// Document Library & Multi-Doc AI Modal
function openLibraryModal(preselectDocId = null) {
  closeAllPopovers();
  state.selectedLibraryIds = new Set(state.scopedDocIds);
  state.activeLibraryDocId = preselectDocId || (state.documents[0]?.id ?? null);
  $('#libraryModal').classList.remove('hidden');
  renderLibraryList();
  if (state.activeLibraryDocId) {
    inspectLibraryDoc(state.activeLibraryDocId);
  } else {
    $('#libraryDetail').innerHTML = '<div class="empty-detail"><strong>No documents uploaded</strong><p>Upload a PDF, DOCX, TXT, or Markdown document to begin.</p></div>';
  }
}

$('#openLibraryBtn').onclick = () => openLibraryModal();
$('#menuLibraryBtn').onclick = () => openLibraryModal();
$('#libraryHeaderBtn').onclick = () => openLibraryModal();
$('#scopeButton').onclick = () => openLibraryModal();
$('#closeLibraryModal').onclick = () => $('#libraryModal').classList.add('hidden');

$('#librarySearch').oninput = renderLibraryList;
$('#libraryTypeFilter').onchange = renderLibraryList;

function renderLibraryList() {
  const q = $('#librarySearch').value.toLowerCase().trim();
  const ext = $('#libraryTypeFilter').value;
  const filtered = state.documents.filter((d) => {
    const matchName = d.filename.toLowerCase().includes(q);
    const matchType = !ext || (d.file_type || '.pdf') === ext;
    return matchName && matchType;
  });

  const selCount = state.selectedLibraryIds.size;
  $('#librarySelectionBar').classList.toggle('hidden', selCount === 0);
  $('#selectedCountLabel').textContent = `${selCount} document${selCount === 1 ? '' : 's'} selected`;
  $('#compareDocsBtn').disabled = selCount < 2 || selCount > 5;

  if (!filtered.length) {
    $('#libraryList').innerHTML = '<p style="padding:14px;color:var(--muted);font-size:13px">No matching documents found.</p>';
    return;
  }

  $('#libraryList').innerHTML = filtered.map((d) => {
    const checked = state.selectedLibraryIds.has(d.id) ? 'checked' : '';
    const active = state.activeLibraryDocId === d.id ? 'active' : '';
    return `
      <div class="lib-doc-row ${active}" data-lib-row="${d.id}">
        <input type="checkbox" data-lib-check="${d.id}" ${checked} aria-label="Select ${escapeHtml(d.filename)}">
        <div class="lib-doc-info">
          <strong>${escapeHtml(d.filename)}</strong>
          <small>${(d.file_type || '.pdf').toUpperCase()} · ${formatBytes(d.file_size_bytes)} · ${d.page_count}p · ${d.chunk_count || 0} chunks</small>
        </div>
      </div>`;
  }).join('');

  $$('[data-lib-check]').forEach((cb) => {
    cb.onclick = (e) => {
      e.stopPropagation();
      const id = cb.dataset.libCheck;
      if (cb.checked) state.selectedLibraryIds.add(id);
      else state.selectedLibraryIds.delete(id);
      renderLibraryList();
    };
  });

  $$('[data-lib-row]').forEach((row) => {
    row.onclick = () => inspectLibraryDoc(row.dataset.libRow);
  });
}

async function inspectLibraryDoc(docId) {
  state.activeLibraryDocId = docId;
  renderLibraryList();
  const doc = state.documents.find((d) => d.id === docId);
  if (!doc) return;

  $('#libraryDetail').innerHTML = `
    <div class="detail-header">
      <div>
        <p class="eyebrow">DOCUMENT DETAILS</p>
        <h3 style="margin:4px 0 0">${escapeHtml(doc.filename)}</h3>
        <small style="color:var(--muted)">${doc.page_count} pages · ${doc.chunk_count || 0} indexed chunks · ${formatBytes(doc.file_size_bytes)}</small>
      </div>
    </div>
    <div class="detail-actions">
      <button type="button" class="primary-button small" id="btnSummarizeExec">AI Summary</button>
      <button type="button" class="secondary-button small" id="btnSummarizeBullet">Bullet Summary</button>
      <button type="button" class="secondary-button small" id="btnLoadChunks">View Chunks</button>
      <button type="button" class="secondary-button small" id="btnScopeSingle">Chat with this doc</button>
    </div>
    <div id="docDetailBody">
      ${doc.summary ? `<h4>Cached Executive Summary</h4>${renderMarkdown(doc.summary)}` : '<p style="color:var(--muted);font-size:13px">Click <strong>AI Summary</strong> to generate a grounded summary, or <strong>View Chunks</strong> to inspect indexed passages.</p>'}
    </div>`;

  $('#btnSummarizeExec').onclick = () => runSummarize(doc.id, 'executive', Boolean(doc.summary));
  $('#btnSummarizeBullet').onclick = () => runSummarize(doc.id, 'bullet', true);
  $('#btnLoadChunks').onclick = () => loadDocChunks(doc.id);
  $('#btnScopeSingle').onclick = async () => {
    await applyChatScope([doc.id]);
    $('#libraryModal').classList.add('hidden');
  };
}

async function runSummarize(docId, style, refresh) {
  $('#docDetailBody').innerHTML = '<p style="color:var(--muted)">Generating grounded summary...</p>';
  try {
    const res = await api(`/documents/${docId}/summarize`, {
      method: 'POST',
      body: JSON.stringify({ style, refresh }),
    });
    const doc = state.documents.find((d) => d.id === docId);
    if (doc && style === 'executive') doc.summary = res.summary;
    $('#docDetailBody').innerHTML = `<h4>${style.charAt(0).toUpperCase() + style.slice(1)} Summary</h4>${renderMarkdown(res.summary)}`;
  } catch (err) {
    $('#docDetailBody').innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
  }
}

async function loadDocChunks(docId) {
  $('#docDetailBody').innerHTML = '<p style="color:var(--muted)">Loading indexed chunks...</p>';
  try {
    const res = await api(`/documents/${docId}/chunks?limit=50`);
    if (!res.chunks.length) {
      $('#docDetailBody').innerHTML = '<p style="color:var(--muted)">No chunks found.</p>';
      return;
    }
    $('#docDetailBody').innerHTML = `
      <p style="font-size:12px;color:var(--muted);margin-top:0">Showing ${res.chunks.length} of ${res.total_chunks} chunks</p>
      ${res.chunks.map((c) => `
        <div class="chunk-preview">
          <header><span>Chunk #${c.chunk_index + 1} · ${escapeHtml(c.section)}</span><span>Page ${c.page}</span></header>
          <div>${escapeHtml(c.text)}</div>
        </div>`).join('')}`;
  } catch (err) {
    $('#docDetailBody').innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
  }
}

async function applyChatScope(ids) {
  state.scopedDocIds = [...ids];
  renderScopeUI();
  if (state.chat) {
    try {
      state.chat = await api(`/chats/${state.chat.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ document_ids: state.scopedDocIds }),
      });
    } catch (err) {
      toast(err.message);
    }
  }
  toast(ids.length ? `Chat scoped to ${ids.length} document(s)` : 'Scope cleared');
}

$('#applyScopeBtn').onclick = async () => {
  await applyChatScope([...state.selectedLibraryIds]);
  $('#libraryModal').classList.add('hidden');
};

$('#compareDocsBtn').onclick = async () => {
  const ids = [...state.selectedLibraryIds];
  if (ids.length < 2 || ids.length > 5) {
    return toast('Select 2 to 5 documents to compare');
  }
  const focus = prompt('Optional focus topic for comparison (leave blank for full comparison):', '') || null;
  $('#libraryDetail').innerHTML = '<p style="color:var(--muted)">Comparing selected documents with AI...</p>';
  try {
    const res = await api('/documents/compare', {
      method: 'POST',
      body: JSON.stringify({ document_ids: ids, focus_topic: focus }),
    });
    $('#libraryDetail').innerHTML = `
      <p class="eyebrow">MULTI-DOCUMENT COMPARISON</p>
      <h4 style="margin:6px 0 12px">${res.documents.map((d) => escapeHtml(d.filename)).join(' vs ')}</h4>
      ${renderMarkdown(res.comparison)}`;
  } catch (err) {
    $('#libraryDetail').innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
  }
};

// Boot
if (state.token) {
  boot();
} else {
  $('#authView').classList.remove('hidden');
}
