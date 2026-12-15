(function () {
  const badge = document.getElementById("live");
  const toasts = document.getElementById("toasts");
  let delay = 1000;
  let refreshTimer = null;

  function setState(state, text) {
    if (!badge) return;
    badge.dataset.state = state;
    badge.querySelector(".txt").textContent = text;
  }

  function toast(html, href) {
    const el = document.createElement(href ? "a" : "div");
    el.className = "toast";
    if (href) el.href = href;
    el.innerHTML = html;
    toasts.appendChild(el);
    requestAnimationFrame(() => el.classList.add("in"));
    setTimeout(() => { el.classList.remove("in"); setTimeout(() => el.remove(), 300); }, 6000);
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  async function refresh(highlightId) {
    const active = document.activeElement;
    if (active && /^(INPUT|SELECT|TEXTAREA)$/.test(active.tagName)) return;
    try {
      const res = await fetch(location.href, { headers: { "X-Live": "1" } });
      if (!res.ok) return;
      const doc = new DOMParser().parseFromString(await res.text(), "text/html");
      for (const sel of [".sidebar .nav", ".main"]) {
        const fresh = doc.querySelectorAll(sel), cur = document.querySelectorAll(sel);
        if (fresh.length === cur.length) cur.forEach((node, i) => node.replaceWith(fresh[i]));
      }
      if (highlightId) {
        document.querySelectorAll(`tr[data-ticket="${highlightId}"]`).forEach(tr => tr.classList.add("flash"));
      }
    } catch (e) {  }
  }

  function scheduleRefresh(id) {
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => refresh(id), 250);
  }

  function describe(ev) {
    const t = ev.ticket || {};
    const subj = `<span class="s"><b>#${t.id}</b> ${esc(t.subject)}</span>`;
    switch (ev.type) {
      case "ticket.created":
        return t.status === "review"
          ? `<span class="k warn">Needs review</span>${subj}`
          : `<span class="k">New ${esc(t.priority)}</span>${subj}<span class="m">${esc(t.team)}${t.assignee ? " · " + esc(t.assignee) : ""}</span>`;
      case "ticket.updated":
        return `<span class="k">${esc(ev.change || "updated")}</span>${subj}<span class="m">${esc(t.team)} · ${esc(t.status)}</span>`;
      case "ticket.reply":
        return `<span class="k">Reply</span>${subj}`;
      case "sla.breached":
        return `<span class="k bad">SLA breached</span>${subj}`;
      default:
        return null;
    }
  }

  function connect() {
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
    ws.onopen = () => { delay = 1000; setState("on", "live"); };
    ws.onmessage = msg => {
      const ev = JSON.parse(msg.data);
      if (ev.type === "hello") return;
      const html = describe(ev);
      if (html) toast(html, ev.ticket ? `/tickets/${ev.ticket.id}` : null);
      scheduleRefresh(ev.ticket && ev.ticket.id);
    };
    ws.onclose = () => {
      setState("off", "reconnecting");
      setTimeout(connect, delay);
      delay = Math.min(delay * 2, 30000);
    };
  }

  if ("WebSocket" in window) connect(); else setState("off", "unavailable");
})();
