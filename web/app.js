"use strict";

/* ---------- state ---------- */

const state = {
  users: [],
  courses: [],
  actorId: Number(localStorage.getItem("klipps.actor")) || null,
  route: { view: "overview", sessionId: null, courseId: null, from: null },
  focusUserId: null,
  peopleQuery: "",
  coursesQuery: "",
};

let processing = false;
let processingPoll = null;

const $ = (sel) => document.querySelector(sel);
const view = () => $("#view");

const NAV_HASH = {
  overview: "#/overview",
  register: "#/attendance",
  people: "#/people",
  courses: "#/courses",
  submissions: "#/inbox",
};

/* ---------- shared helpers ---------- */

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function api(path, { method = "GET", body, form } = {}) {
  const opts = { method, headers: {} };
  if (form) {
    opts.body = form;
  } else if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function uploadWithProgress(url, form, { onProgress, onUploaded } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
    };
    xhr.upload.onload = () => {
      if (onUploaded) onUploaded();
    };
    xhr.onload = () => {
      let data = {};
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = {};
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(new Error(data.detail || `Request failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Network error while uploading."));
    xhr.send(form);
  });
}

function actorParams() {
  return state.actorId ? `actor_user_id=${state.actorId}` : "";
}

function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.setAttribute("role", isError ? "alert" : "status");
  el.classList.toggle("is-error", isError);
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, 3500);
}

function actor() {
  return state.users.find((u) => u.id === state.actorId) || null;
}

function userName(id) {
  const u = state.users.find((x) => x.id === Number(id));
  return u ? u.name : `#${id}`;
}

function pill(status, label) {
  return `<span class="status-pill status-${esc(status)}">${esc(label)}</span>`;
}

function stamp(status) {
  const label = { draft: "Draft", processing: "Processing", submitted: "Submitted", approved: "Submitted" }[status] || status;
  return pill(status, label);
}

function mark(status) {
  const label = { present: "Present", absent: "Absent", review: "Needs review" }[status] || status;
  return pill(status, label);
}

function countsLine(records) {
  if (!Array.isArray(records)) return "";
  const c = { present: 0, absent: 0, review: 0 };
  for (const r of records) if (c[r.status] !== undefined) c[r.status] += 1;
  return `<span class="counts"><b>${c.present}</b> present <span aria-hidden="true">·</span> <b>${c.absent}</b> absent <span aria-hidden="true">·</span> <b>${c.review}</b> to review</span>`;
}

function formatDate(value) {
  if (!value) return "Date not set";
  const date = new Date(`${value}T00:00:00`);
  return Number.isNaN(date.getTime()) ? value : new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric" }).format(date);
}

function canAssistFace(me, person) {
  if (!me || !person) return false;
  if (me.id === person.id) return true;
  if (me.role !== "lecturer" || person.role !== "student") return false;
  return state.courses.some((course) =>
    Number(course.lecturer_id) === me.id && (course.enrolled_student_ids || []).includes(person.id));
}

function stopProcessingPoll() {
  if (processingPoll) {
    clearTimeout(processingPoll);
    processingPoll = null;
  }
}

const PROCESSING_POLL_MS = 1500;
const PROCESSING_POLL_LIMIT_MS = 10 * 60 * 1000;

function startProcessingPoll(sessionId) {
  stopProcessingPoll();
  const startedAt = Date.now();
  let consecutiveFailures = 0;
  const stopWithMessage = (message) => {
    stopProcessingPoll();
    const label = document.querySelector("#processing-label");
    if (label) label.textContent = message;
    toast(message, true);
  };
  const tick = async () => {
    processingPoll = null;
    if (state.route.sessionId !== sessionId) return;
    if (Date.now() - startedAt > PROCESSING_POLL_LIMIT_MS) {
      stopWithMessage("Processing is taking longer than expected. Reload the page to check again.");
      return;
    }
    try {
      const status = await api(`/sessions/${sessionId}/status?${actorParams()}`);
      consecutiveFailures = 0;
      if (state.route.sessionId !== sessionId) return;
      if (status.status !== "processing") {
        if (status.processing_error) toast(status.processing_error, true);
        else toast("Recording processed.");
        await routeFromHash();
        return;
      }
    } catch (err) {
      consecutiveFailures += 1;
      if (consecutiveFailures >= 5) {
        stopWithMessage(`Could not check processing status: ${err.message}`);
        return;
      }
    }
    if (state.route.sessionId === sessionId) {
      processingPoll = setTimeout(tick, PROCESSING_POLL_MS);
    }
  };
  processingPoll = setTimeout(tick, PROCESSING_POLL_MS);
}

/* ---------- routing ---------- */

const TOP_LEVEL_ROUTES = new Set(["overview", "people", "courses", "inbox", "attendance"]);

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const parts = raw.split("/").filter(Boolean);
  const head = TOP_LEVEL_ROUTES.has(parts[0]) ? parts[0] : "overview";
  const route = { view: head, sessionId: null, courseId: null, from: null };
  if (head === "attendance") {
    if (parts[1] === "course" && parts[2]) route.courseId = Number(parts[2]) || null;
    if (parts[1] === "session" && parts[2]) {
      route.sessionId = Number(parts[2]) || null;
      route.from = "attendance";
    }
  } else if (head === "inbox" && parts[1] === "session" && parts[2]) {
    route.sessionId = Number(parts[2]) || null;
    route.from = "inbox";
  }
  return route;
}

function navViewFor(route) {
  if (route.sessionId) return route.from === "inbox" ? "submissions" : "register";
  if (route.view === "attendance") return "register";
  if (route.view === "inbox") return "submissions";
  return route.view;
}

function syncNavigation() {
  const navView = navViewFor(state.route);
  document.querySelectorAll(".nav-item").forEach((item) => {
    const active = item.dataset.view === navView;
    item.classList.toggle("is-active", active);
    if (active) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  });
  const inbox = document.querySelector('.nav-item[data-view="submissions"]');
  if (inbox) inbox.hidden = actor()?.role !== "lecturer";
  const activeButton = document.querySelector(`.nav-item[data-view="${navView}"]`);
  const title = activeButton?.textContent.trim() || "Overview";
  $("#view-title").textContent = title;
  document.title = `${title} | Klipps`;
}

function navigate(hash) {
  if (location.hash === hash) {
    routeFromHash();
    return;
  }
  location.hash = hash;
}

let routeToken = 0;

async function route() {
  const token = ++routeToken;
  stopProcessingPoll();
  const timer = setTimeout(() => {
    if (token === routeToken) view().innerHTML = skeletonHTML();
  }, 120);
  view().setAttribute("aria-busy", "true");
  try {
    const r = state.route;
    if (r.sessionId) await renderSession(r.sessionId);
    else if (r.view === "attendance") await renderRegister();
    else if (r.view === "people") await renderPeople();
    else if (r.view === "courses") await renderCourses();
    else if (r.view === "inbox") await renderSubmissions();
    else await renderOverview();
  } catch (err) {
    if (token === routeToken) {
      view().innerHTML = `<div class="sheet"><p class="error-text" role="alert">${esc(err.message)}</p></div>`;
    }
  } finally {
    clearTimeout(timer);
    view().setAttribute("aria-busy", "false");
  }
}

async function routeFromHash() {
  state.route = parseHash();
  syncNavigation();
  await route();
}

/* ---------- boot ---------- */

async function boot() {
  view().innerHTML = skeletonHTML();
  try {
    [state.users, state.courses] = await Promise.all([api("/users"), api("/courses")]);
  } catch (err) {
    view().innerHTML = `<div class="sheet"><p class="error-text" role="alert">Could not reach the Klipps API: ${esc(err.message)}</p></div>`;
    return;
  }
  if (!state.actorId || !state.users.some((u) => u.id === state.actorId)) {
    state.actorId = state.users[0]?.id ?? null;
  }
  renderActorPicker();
  wireNav();
  if (!location.hash) history.replaceState(null, "", "#/overview");
  window.addEventListener("hashchange", () => { routeFromHash(); });
  window.addEventListener("beforeunload", (event) => {
    if (!processing) return;
    event.preventDefault();
    event.returnValue = "";
  });
  await routeFromHash();
}

function renderActorPicker() {
  const sel = $("#actor-select");
  sel.disabled = state.users.length === 0;
  sel.innerHTML = state.users.length
    ? state.users.map((u) => `<option value="${esc(u.id)}" ${u.id === state.actorId ? "selected" : ""}>${esc(u.name)} · ${esc(u.role)}</option>`).join("")
    : `<option value="">Create a profile first</option>`;
  syncNavigation();
  sel.onchange = async () => {
    state.actorId = Number(sel.value) || null;
    localStorage.setItem("klipps.actor", String(state.actorId));
    state.focusUserId = null;
    syncNavigation();
    await route();
  };
}

function wireNav() {
  $("#nav").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (!btn) return;
    navigate(NAV_HASH[btn.dataset.view] || "#/overview");
  });
}

/* ---------- skeletons ---------- */

function skeletonHTML() {
  return `<div class="skeleton" aria-hidden="true">
    <div class="skeleton-block skeleton-title"></div>
    <div class="skeleton-block skeleton-line short"></div>
    <div class="skeleton-row"><div class="skeleton-block skeleton-card"></div><div class="skeleton-block skeleton-card"></div></div>
    <div class="skeleton-block skeleton-panel"></div>
    <div class="skeleton-block skeleton-line"></div>
    <div class="skeleton-block skeleton-line short"></div>
  </div>`;
}

/* ---------- Overview ---------- */

async function renderOverview() {
  const me = actor();
  if (!me) {
    view().innerHTML = `<section class="sheet welcome-panel">
      <p class="eyebrow">GET STARTED</p>
      <h2>Set up your attendance workspace</h2>
      <p>Create a student or lecturer profile to begin. Students add a face photo, lecturers set up courses and assign a representative, then the rep records attendance from class video.</p>
      <button class="btn btn-primary" id="start-registration">Create a profile</button>
    </section>
    <section class="workflow-strip" aria-label="Attendance workflow">
      <div class="workflow-step"><span>01</span><strong>Register a person</strong><small>Student or lecturer</small></div>
      <div class="workflow-step"><span>02</span><strong>Set up a course</strong><small>Lecturer enrolls students and assigns a rep</small></div>
      <div class="workflow-step"><span>03</span><strong>Record attendance</strong><small>Rep uploads video, reviews matches, submits</small></div>
    </section>`;
    $("#start-registration").onclick = () => navigate("#/people");
    return;
  }

  const myCourses = coursesForActor();
  const hasFace = Boolean(me.has_face);
  const isLecturer = me.role === "lecturer";
  let myAttendance = [];
  if (me.role === "student") {
    try {
      myAttendance = await api(`/students/${me.id}/attendance?actor_user_id=${me.id}`);
    } catch (err) {
      myAttendance = [];
    }
  }
  const intro = isLecturer
    ? "Manage course rosters and review attendance submitted by course representatives."
    : "Your course representative can record class attendance here after a lecturer assigns them.";
  const nextTask = isLecturer
    ? `<div class="next-task-copy"><span class="task-label">LECTURER TASK</span><h3>Set up a course roster</h3><p>Create a course, enroll students, and appoint a course representative.</p><button class="btn btn-primary" data-go="courses">Manage courses</button></div>`
    : !hasFace
      ? `<div class="next-task-copy"><span class="task-label">PROFILE SETUP</span><h3>Add a face photo</h3><p>A clear, front-facing photo is needed before your face can be matched in class video.</p><button class="btn btn-primary" data-go="people">Complete profile</button></div>`
      : myCourses.length
        ? `<div class="next-task-copy"><span class="task-label">COURSE REPRESENTATIVE</span><h3>Take attendance for your course</h3><p>Choose your course, add session details, then upload the class recording.</p><button class="btn btn-primary" data-go="register">Open attendance</button></div>`
        : `<div class="next-task-copy"><span class="task-label">STUDENT PROFILE</span><h3>Waiting for course assignment</h3><p>A lecturer needs to enroll you in a course and assign you as its representative before you can open a register.</p><button class="btn btn-secondary" data-go="courses">View courses</button></div>`;

  view().innerHTML = `<section class="welcome-row">
      <div><p class="eyebrow">ATTENDANCE WORKSPACE</p><h2>Welcome, ${esc(me.name)}</h2><p>${esc(intro)}</p></div>
      <span class="role-badge">${esc(me.role)}</span>
    </section>
    <section class="next-task">
      <div class="next-task-mark" aria-hidden="true">${isLecturer ? "C" : "A"}</div>
      ${nextTask}
    </section>
    <section class="section-block">
      <div class="section-heading"><div><p class="eyebrow">HOW IT WORKS</p><h2>From profile to submitted attendance</h2></div></div>
      <div class="workflow-strip">
        <div class="workflow-step"><span>01</span><strong>Register</strong><small>Student details and face photo</small></div>
        <div class="workflow-step"><span>02</span><strong>Prepare course</strong><small>Lecturer enrolls students and assigns a rep</small></div>
        <div class="workflow-step"><span>03</span><strong>Record and review</strong><small>Rep uploads video and resolves uncertain matches</small></div>
        <div class="workflow-step"><span>04</span><strong>Submit</strong><small>Lecturer receives the final attendance</small></div>
      </div>
    </section>
    <section class="section-block">
      <div class="section-heading"><div><p class="eyebrow">YOUR ACCESS</p><h2>${isLecturer ? "Courses you teach" : "Courses assigned to you"}</h2></div>
        <button class="btn btn-secondary btn-small" data-go="courses">View courses</button>
      </div>
      ${myCourses.length ? `<div class="course-list">${myCourses.map((course) => `
        <div class="course-row">
          <div class="course-code">${esc(course.code)}</div>
          <div class="course-row-main"><strong>${esc(course.title)}</strong><span>${esc(course.lecturer_name)} · ${(course.enrolled_student_ids || []).length} students</span></div>
          <span class="status-pill ${isLecturer ? "status-neutral" : "status-success"}">${isLecturer ? "Lecturer" : "Representative"}</span>
          ${!isLecturer ? `<button class="text-button" data-go="register">Attendance <span aria-hidden="true">→</span></button>` : ""}
        </div>`).join("")}</div>` : `<div class="empty-state"><strong>No course access yet</strong><p>${isLecturer ? "Create your first course and enroll students." : "Your lecturer will assign your courses and representative role."}</p></div>`}
    </section>
    ${me.role === "student" ? `<section class="section-block">
      <div class="section-heading">
        <div><p class="eyebrow">MY ATTENDANCE</p><h2>Submitted attendance</h2></div>
        <span class="status-pill status-neutral">${myAttendance.length} ${myAttendance.length === 1 ? "record" : "records"}</span>
      </div>
      ${myAttendance.length ? `<div class="table-wrap"><table>
        <thead><tr><th scope="col">Date</th><th scope="col">Course</th><th scope="col">Session</th><th scope="col">Attendance</th></tr></thead>
        <tbody>${myAttendance.map((record) => `<tr>
          <td class="mono">${esc(formatDate(record.session_date))}</td>
          <td><strong>${esc(record.course_code)}</strong> <span class="muted">${esc(record.canonical_course_title || "")}</span></td>
          <td>${esc(record.course_name || record.course_title || "Session")}</td>
          <td>${mark(record.status)}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : `<div class="empty-state"><strong>No submitted attendance yet</strong><p>When a course representative submits a session, your record appears here.</p></div>`}
    </section>` : ""}
    <p class="prototype-note"><strong>Prototype mode:</strong> there is no sign-in yet. Use the identity selector above to test the lecturer and student journeys.</p>`;

  view().querySelectorAll("[data-go]").forEach((button) => {
    button.onclick = () => navigate(NAV_HASH[button.dataset.go] || "#/overview");
  });
}

/* ---------- Attendance ---------- */

function coursesForActor() {
  const me = actor();
  if (!me) return [];
  if (me.role === "lecturer") return state.courses.filter((c) => Number(c.lecturer_id) === me.id);
  return state.courses.filter((c) => (c.course_rep_student_ids || []).includes(me.id));
}

async function renderRegister() {
  const me = actor();
  if (!me) {
    view().innerHTML = `<div class="empty-state"><strong>No profiles yet</strong><p>Create a profile in People before viewing attendance.</p><button class="btn btn-primary" data-go="people">Create a profile</button></div>`;
    view().querySelector("[data-go]").onclick = () => navigate("#/people");
    return;
  }

  const courses = coursesForActor();
  if (!courses.length) {
    view().innerHTML = `<div class="sheet"><div class="empty">${me.role === "lecturer"
      ? "You have no courses yet. Set one up under Courses."
      : "You are not a course representative yet. Once a lecturer assigns you under Courses, registers for that course appear here."}</div></div>`;
    return;
  }

  let courseId = state.route.courseId;
  if (!courseId || !courses.some((c) => c.id === courseId)) {
    courseId = courses[0].id;
    history.replaceState(null, "", `#/attendance/course/${courseId}`);
    state.route = parseHash();
  }
  const course = courses.find((c) => c.id === courseId);
  const isRep = me.role === "student" && (course.course_rep_student_ids || []).includes(me.id);

  let sessions = [];
  try {
    sessions = await api(`/courses/${course.id}/sessions?${actorParams()}`);
  } catch (err) {
    view().innerHTML = `<div class="sheet"><p class="error-text">${esc(err.message)}</p></div>`;
    return;
  }
  if (state.route.view !== "attendance" || state.route.sessionId || state.route.courseId !== course.id) return;

  view().innerHTML = `<div class="sheet">
    <div class="chips">
      ${courses.map((c) => `<button class="chip ${c.id === courseId ? "is-active" : ""}" data-course="${esc(c.id)}">${esc(c.code)} · ${esc(c.title)}</button>`).join("")}
    </div>
    <div class="section-heading">
      <div><p class="eyebrow">${esc(course.code)} · ${esc(course.lecturer_name)}</p><h2>${esc(course.title)}</h2></div>
      <span class="status-pill status-neutral">${course.enrolled_student_ids.length} enrolled</span>
    </div>
    ${isRep ? `<section class="card session-create-card">
      <div class="section-heading"><div><p class="eyebrow">NEW ATTENDANCE SESSION</p><h3>Describe this class</h3></div></div>
      <p class="supporting-copy">The session date is applied automatically. Add a name and topic so the lecturer can recognize the register.</p>
      <form id="session-form" class="form-grid">
        <div class="field"><label for="sf-name">Session name</label><input id="sf-name" name="course_name" required maxlength="120" placeholder="Week 4 lecture"></div>
        <div class="field"><label for="sf-title">Class title or topic</label><input id="sf-title" name="course_title" required maxlength="160" placeholder="Introduction to data structures"></div>
        <div class="field"><label for="sf-room">Room <span class="optional-label">Optional</span></label><input id="sf-room" name="room" maxlength="80" placeholder="Science block, room 204"></div>
        <div class="field"><label for="sf-topic">Topic details <span class="optional-label">Optional</span></label><input id="sf-topic" name="topic" maxlength="160" placeholder="Trees and graph traversal"></div>
        <div class="field field-wide"><label for="sf-notes">Notes for the lecturer <span class="optional-label">Optional</span></label><textarea id="sf-notes" name="notes" rows="2" maxlength="500" placeholder="Anything to know about this session"></textarea></div>
        <p class="form-hint field-wide">Date: set automatically when the session is created.</p>
        <p class="error-text field-wide" id="session-error" hidden></p>
        <div class="field-wide"><button class="btn btn-primary" id="create-session" type="submit">Create session and add video</button></div>
      </form>
    </section>` : ""}
    <div class="section-heading session-list-heading"><div><p class="eyebrow">SESSION HISTORY</p><h3>Attendance sessions</h3></div></div>
    ${sessions.length ? sessions.map((s) => `
      <button class="ledger-row" data-session="${esc(s.id)}">
        <span class="ledger-date">${esc(formatDate(s.session_date))}</span>
        <span class="ledger-row-main">
          <span class="ledger-title">${esc(s.course_name || s.course_title || "Session")}</span>
          <span class="ledger-sub">${esc(s.course_title || "")} · ${esc(userName(s.created_by))}${s.metadata && s.metadata.topic ? ` · ${esc(s.metadata.topic)}` : ""}</span>
        </span>
        ${stamp(s.status)}
      </button>`).join("") : `<div class="empty-state"><strong>No attendance sessions yet</strong><p>${isRep ? "Describe the class above to create the first session." : "A course representative has not recorded a class yet."}</p></div>`}
  </div>`;

  view().querySelectorAll(".chip").forEach((b) => {
    b.onclick = () => navigate(`#/attendance/course/${b.dataset.course}`);
  });
  view().querySelectorAll(".ledger-row").forEach((b) => {
    b.onclick = () => navigate(`#/attendance/session/${b.dataset.session}`);
  });

  const sessionForm = $("#session-form");
  if (sessionForm) sessionForm.onsubmit = async (event) => {
    event.preventDefault();
    const formData = new FormData(sessionForm);
    const submitButton = $("#create-session");
    const error = $("#session-error");
    error.hidden = true;
    submitButton.disabled = true;
    try {
      const metadata = {
        room: String(formData.get("room") || "").trim(),
        topic: String(formData.get("topic") || "").trim(),
        notes: String(formData.get("notes") || "").trim(),
      };
      Object.keys(metadata).forEach((key) => {
        if (!metadata[key]) delete metadata[key];
      });
      const s = await api("/sessions", {
        method: "POST",
        body: {
          created_by: me.id,
          course_id: course.id,
          course_name: String(formData.get("course_name") || "").trim(),
          course_title: String(formData.get("course_title") || "").trim(),
          metadata,
        },
      });
      navigate(`#/attendance/session/${s.id}`);
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
      submitButton.disabled = false;
    }
  };
}

/* ---------- Session detail: the register itself ---------- */

async function renderSession(sessionId) {
  let s;
  try {
    s = await api(`/sessions/${sessionId}?${actorParams()}`);
  } catch (err) {
    toast(err.message, true);
    navigate(state.route.from === "inbox" ? "#/inbox" : "#/attendance");
    return;
  }
  if (state.route.sessionId !== sessionId) return;

  const me = actor();
  const records = s.records || [];
  const isDraft = s.status === "draft";
  const isProcessing = s.status === "processing";
  const course = state.courses.find((c) => c.id === s.course_id);
  const isRep = Boolean(me && course && me.role === "student" && (course.course_rep_student_ids || []).includes(me.id));
  const canAct = isDraft && isRep;
  const canDelete = isDraft && Boolean(me) && (isRep || (me.role === "lecturer" && course && Number(course.lecturer_id) === me.id));
  const enrolled = course ? (course.enrolled_student_ids || []).map((id) => ({ id, name: userName(id) })) : [];
  const metaBits = Object.entries(s.metadata || {})
    .filter(([k, v]) => !["course_name", "course_title", "course_code"].includes(k) && v !== "")
    .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`);
  const reviewCount = records.filter((record) => record.status === "review").length;
  const stage = s.status === "submitted" ? 3 : isProcessing ? 2 : records.length ? (reviewCount ? 2 : 3) : 1;

  const recordRows = records.map((r) => {
    const name = r.student_name
      ? `<span class="roster-name">${esc(r.student_name)}</span> <span class="mono" style="font-size:11px;color:var(--muted)">${esc(r.student_reg_number || "")}</span>`
      : `<span class="unknown-face">unidentified face</span>`;
    const note = r.evidence && r.evidence.note
      ? `<div class="mark-note">${esc(r.evidence.note)}</div>` : "";
    let actions = "";
    if (canAct && r.status === "review") {
      if (r.student_id) {
        actions = `<button class="btn btn-small btn-primary" data-resolve="${esc(r.id)}" data-present="1" data-student="${esc(r.student_id)}">Mark present</button>
                   <button class="btn btn-small btn-ghost" data-resolve="${esc(r.id)}" data-present="0">Dismiss</button>`;
      } else {
        actions = `<select class="resolve-student" data-for="${esc(r.id)}">
                     <option value="">Assign to…</option>
                     ${enrolled.map((st) => `<option value="${esc(st.id)}">${esc(st.name)}</option>`).join("")}
                   </select>
                   <button class="btn btn-small btn-primary" data-resolve="${esc(r.id)}" data-present="1">Mark present</button>
                   <button class="btn btn-small btn-ghost" data-resolve="${esc(r.id)}" data-present="0">Dismiss</button>`;
      }
    } else if (canAct && r.status === "absent" && r.student_id) {
      actions = `<button class="btn btn-small btn-ghost" data-resolve="${esc(r.id)}" data-present="1" data-student="${esc(r.student_id)}">Actually present</button>`;
    }
    return `<tr>
      <td>${name}${note}</td>
      <td>${mark(r.status)}</td>
      <td class="conf">${r.confidence != null ? (r.confidence * 100).toFixed(0) + "%" : "Not matched"}</td>
      <td><div class="row-actions">${actions}</div></td>
    </tr>`;
  }).join("");

  view().innerHTML = `<div class="sheet">
    <button class="back-link" id="back">← ${state.route.from === "inbox" ? "Lecturer inbox" : "All attendance"}</button>
    <div class="detail-head">
      <div>
        <h2>${esc(s.course_name || s.course_title || "Attendance session")}</h2>
        <div class="detail-meta">${esc(course?.code || "")} · ${esc(s.course_title || "")} · recorded ${esc(formatDate(s.session_date))} · rep ${esc(userName(s.created_by))}</div>
      </div>
      ${stamp(s.status)}
    </div>
    ${metaBits.length ? `<dl class="session-meta">${metaBits.map((bit) => {
      const [label, ...value] = bit.split(": ");
      return `<div><dt>${esc(label)}</dt><dd>${esc(value.join(": "))}</dd></div>`;
    }).join("")}</dl>` : ""}
    ${s.processing_error ? `<div class="card processing-error" role="alert">
      <strong>Video processing failed</strong>
      <p>${esc(s.processing_error)}</p>
    </div>` : ""}

    <ol class="session-progress" aria-label="Attendance session progress">
      <li class="${stage >= 1 ? "is-current" : ""}"><span>1</span>Upload video</li>
      <li class="${stage >= 2 ? "is-current" : ""}"><span>2</span>Review matches</li>
      <li class="${stage >= 3 ? "is-current" : ""}"><span>3</span>Submit to lecturer</li>
    </ol>

    ${canDelete ? `<div class="toolbar toolbar-end">
      <button class="btn btn-danger btn-small" id="delete-session">Delete draft session</button>
    </div>` : ""}

    ${isProcessing ? `<div class="card recording-card" role="status" aria-live="polite">
      <p class="eyebrow">STEP 1 · CLASS VIDEO</p>
      <h3>Processing the class recording</h3>
      <p class="supporting-copy">Klipps is matching faces in the background. This page updates automatically when it finishes, and processing continues if you leave and come back.</p>
      <div class="upload-progress">
        <div class="progress-track" role="progressbar" aria-label="Video processing in progress" aria-valuetext="Processing">
          <div class="progress-fill is-indeterminate" style="width:100%"></div>
        </div>
        <span class="progress-label" id="processing-label">Matching faces on the server…</span>
      </div>
    </div>` : ""}

    ${canAct ? `
    <div class="card recording-card">
      <p class="eyebrow">STEP 1 · CLASS VIDEO</p>
      <h3>Upload the class recording</h3>
      <p class="supporting-copy">Klipps checks sampled frames against face photos for students enrolled in ${esc(course?.code || "this course")}. Processing runs in the background on this server, so you can leave this page and come back later.</p>
      <div class="toolbar">
        <label class="btn btn-primary file-btn" id="video-btn">Choose class video<input type="file" id="video-input" accept="video/*" aria-label="Choose class video"></label>
        <div class="upload-progress" id="video-progress" hidden>
          <div class="progress-track" role="progressbar" aria-label="Video upload progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
            <div class="progress-fill" id="video-fill"></div>
          </div>
          <span class="progress-label" id="video-label" role="status" aria-live="polite">Uploading…</span>
        </div>
      </div>
    </div>` : ""}

    <section class="section-block">
      <div class="section-heading">
        <div><p class="eyebrow">ATTENDANCE RECORD</p><h3>Student matches</h3></div>
        ${countsLine(records)}
      </div>
      ${records.length ? `<table>
        <thead><tr><th scope="col">Student / detection</th><th scope="col">Attendance</th><th scope="col">Match confidence</th><th scope="col">${canAct ? "Review action" : ""}</th></tr></thead>
        <tbody>${recordRows}</tbody>
      </table>` : `<div class="empty-state"><strong>No attendance records yet</strong><p>${isProcessing ? "The class recording is still processing." : isDraft ? "Upload a class recording to identify enrolled students." : "No attendance records were saved for this session."}</p></div>`}
      ${canAct && records.length && !records.some((r) => r.status === "review") ? `
        <div class="submit-panel">
          <div><strong>All matches reviewed</strong><span>Attendance is ready to send to ${esc(course?.lecturer_name || "the lecturer")}.</span></div>
          <button class="btn btn-primary" id="submit-btn">Submit attendance</button>
        </div>` : ""}
      ${canAct && records.some((r) => r.status === "review") ? `<p class="review-hint"><strong>${reviewCount} item${reviewCount === 1 ? "" : "s"} need${reviewCount === 1 ? "s" : ""} review.</strong> Resolve each item before submitting attendance.</p>` : ""}
      ${!isDraft && !isProcessing ? `<div class="toolbar toolbar-end">
        <button class="btn btn-secondary" id="print-btn">Print attendance</button>
      </div>` : ""}
    </section>
  </div>`;

  $("#back").onclick = () => navigate(state.route.from === "inbox" ? "#/inbox" : `#/attendance/course/${s.course_id}`);

  const printBtn = $("#print-btn");
  if (printBtn) printBtn.onclick = () => window.print();

  const deleteBtn = $("#delete-session");
  if (deleteBtn) {
    deleteBtn.onclick = async () => {
      if (!confirm("Delete this draft session and all of its attendance records? This cannot be undone.")) return;
      deleteBtn.disabled = true;
      try {
        await api(`/sessions/${s.id}?actor_user_id=${me.id}`, { method: "DELETE" });
        toast("Session deleted.");
        state.courses = await api("/courses");
        navigate(`#/attendance/course/${s.course_id}`);
      } catch (err) {
        toast(err.message, true);
        deleteBtn.disabled = false;
      }
    };
  }

  const videoInput = $("#video-input");
  if (videoInput) {
    videoInput.onchange = async () => {
      const file = videoInput.files[0];
      if (!file) return;
      const progress = $("#video-progress");
      const fill = $("#video-fill");
      const bar = progress.querySelector('[role="progressbar"]');
      const label = $("#video-label");
      const form = new FormData();
      form.append("video", file);
      form.append("actor_user_id", String(me.id));
      progress.hidden = false;
      videoInput.disabled = true;
      $("#video-btn").classList.add("is-busy");
      processing = true;
      fill.classList.remove("is-indeterminate");
      fill.style.width = "0%";
      label.textContent = `Uploading ${file.name}…`;
      try {
        await uploadWithProgress(`/sessions/${s.id}/video`, form, {
          onProgress: (ratio) => {
            const pct = Math.round(ratio * 100);
            fill.style.width = `${pct}%`;
            bar.setAttribute("aria-valuenow", String(pct));
            label.textContent = `Uploading ${file.name}… ${pct}%`;
          },
          onUploaded: () => {
            fill.classList.add("is-indeterminate");
            fill.style.width = "";
            bar.removeAttribute("aria-valuenow");
            label.textContent = "Upload complete. Processing on the server…";
          },
        });
        toast("Video uploaded. Processing the class recording...");
      } catch (err) {
        toast(err.message, true);
      } finally {
        processing = false;
      }
      if (state.route.sessionId !== s.id) return;
      await routeFromHash();
    };
  }

  view().querySelectorAll("[data-resolve]").forEach((btn) => {
    btn.onclick = async () => {
      const recordId = btn.dataset.resolve;
      const markPresent = btn.dataset.present === "1";
      let studentId = btn.dataset.student ? Number(btn.dataset.student) : null;
      if (markPresent && !studentId) {
        const sel = view().querySelector(`.resolve-student[data-for="${recordId}"]`);
        studentId = sel ? Number(sel.value) || null : null;
        if (!studentId) return toast("Choose which student this face belongs to before marking present.", true);
      }
      if (!markPresent && !confirm("Dismiss this face? The student stays marked absent.")) return;
      btn.disabled = true;
      try {
        await api(`/sessions/${s.id}/records/${recordId}/resolve`, {
          method: "POST",
          body: { actor_user_id: me.id, student_id: studentId, mark_present: markPresent },
        });
        await routeFromHash();
      } catch (err) {
        toast(err.message, true);
        btn.disabled = false;
      }
    };
  });

  const submitBtn = $("#submit-btn");
  if (submitBtn) {
    submitBtn.onclick = async () => {
      if (!confirm("Submit this attendance to the lecturer? Submitted records can no longer be edited.")) return;
      submitBtn.disabled = true;
      submitBtn.textContent = "Handing in…";
      try {
        await api(`/sessions/${s.id}/submit`, { method: "POST", body: { actor_user_id: me.id } });
        toast("Attendance submitted to the lecturer.");
        await routeFromHash();
      } catch (err) {
        toast(err.message, true);
        submitBtn.disabled = false;
        submitBtn.textContent = "Submit attendance";
      }
    };
  }

  if (isProcessing) startProcessingPoll(s.id);
}

/* ---------- People and face profiles ---------- */

async function renderPeople() {
  const me = actor();
  const focused = state.users.find((u) => u.id === state.focusUserId);
  const canUploadFocused = focused && canAssistFace(me, focused);
  const showPeopleSearch = state.users.length > 5;
  view().innerHTML = `<section class="page-intro"><p class="eyebrow">PEOPLE</p><h2>Profiles and face photos</h2><p>Create student and lecturer profiles. Each student needs a clear face photo before attendance matching.</p></section>
    ${focused ? `<section class="card profile-next-step">
      <div class="step-number">1</div>
      <div class="profile-next-copy"><p class="eyebrow">PROFILE CREATED</p><h3>${esc(focused.name)} <span class="status-pill status-neutral">${esc(focused.role)}</span></h3>
        <p>${focused.role === "student" ? "Next, add a clear face photo. Klipps uses it to compare faces found in class recordings." : "Lecturer profiles can manage courses and review submitted attendance."}</p>
        ${focused.role === "student" && !focused.has_face ? `<strong class="required-note">Face photo required for attendance matching</strong>` : ""}
      </div>
      ${canUploadFocused ? `<label class="btn btn-primary file-btn">${focused.has_face ? "Replace face photo" : "Add face photo"}<input type="file" accept="image/jpeg,image/png,image/webp" data-face="${esc(focused.id)}" aria-label="Upload face photo for ${esc(focused.name)}"></label>` : ""}
    </section>` : ""}
    <div class="people-layout">
      <section class="card">
        <p class="eyebrow">NEW PROFILE</p><h3>Create a person</h3>
        <p class="supporting-copy">Enter the details used to identify a student or lecturer in the attendance system.</p>
        <form id="user-form" class="form-grid">
          <div class="field field-wide"><label for="uf-name">Full name</label><input id="uf-name" name="name" required autocomplete="name" maxlength="120"></div>
          <div class="field"><label for="uf-email">Email address</label><input id="uf-email" name="email" type="email" required autocomplete="email" maxlength="254"></div>
          <div class="field"><label for="uf-reg">Registration number</label><input id="uf-reg" name="reg_number" required maxlength="80"></div>
          <div class="field field-wide"><label for="uf-role">Role</label><select id="uf-role" name="role"><option value="student">Student</option><option value="lecturer">Lecturer</option></select></div>
          <p class="error-text field-wide" id="user-error" role="alert" hidden></p>
          <div class="field-wide"><button class="btn btn-primary" type="submit">Create profile</button></div>
        </form>
      </section>
      <section class="card people-roster">
        <div class="section-heading"><div><p class="eyebrow">REGISTERED USERS</p><h3>People in Klipps</h3></div><span class="status-pill status-neutral">${state.users.length} total</span></div>
        ${showPeopleSearch ? `<div class="list-search">
          <label class="sr-only" for="people-search">Search people</label>
          <input id="people-search" type="search" placeholder="Search name, email, registration number or role" value="${esc(state.peopleQuery)}">
        </div>` : ""}
        ${state.users.length ? `<div class="table-wrap"><table class="people-table">
          <thead><tr><th scope="col">Person</th><th scope="col">Registration number</th><th scope="col">Role</th><th scope="col">Face photo</th><th scope="col">Action</th></tr></thead>
          <tbody>${state.users.map((u) => {
            const canUpload = canAssistFace(me, u);
            const searchText = [u.name, u.email, u.reg_number, u.role, u.is_course_rep ? "course rep" : ""].join(" ").toLowerCase();
            return `<tr data-search="${esc(searchText)}">
              <td><div class="person-cell"><span class="avatar" aria-hidden="true">${esc((u.name || "?")[0].toUpperCase())}</span><span><strong>${esc(u.name)}</strong><small>${esc(u.email)}</small></span></div></td>
              <td class="mono">${esc(u.reg_number)}</td>
              <td><span class="status-pill status-neutral">${esc(u.role)}</span>${u.is_course_rep ? `<span class="status-pill status-success rep-pill">Course rep</span>` : ""}</td>
              <td><span class="face-state ${u.has_face ? "on" : u.role === "student" ? "off" : ""}">${u.has_face ? "Photo on file" : u.role === "student" ? "Required" : "Optional"}</span></td>
              <td>${canUpload ? `<label class="btn btn-secondary btn-small file-btn">${u.has_face ? "Replace" : "Upload"}<input type="file" accept="image/jpeg,image/png,image/webp" data-face="${esc(u.id)}" aria-label="${u.has_face ? "Replace" : "Upload"} face photo for ${esc(u.name)}"></label>` : `<span class="muted">No access</span>`}</td>
            </tr>`;
          }).join("")}</tbody>
        </table></div>
        ${showPeopleSearch ? `<p class="muted list-filter-empty" id="people-filter-empty" hidden>No people match that search.</p>` : ""}` : `<div class="empty-state"><strong>No profiles yet</strong><p>Create a student or lecturer profile to begin.</p></div>`}
      </section>
    </div>
    <p class="prototype-note"><strong>Privacy note:</strong> face photos and embeddings are stored locally in this prototype's SQLite database and files folder.</p>`;

  $("#user-form").onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const err = $("#user-error");
    const submitButton = e.target.querySelector('button[type="submit"]');
    err.hidden = true;
    submitButton.disabled = true;
    try {
      const u = await api("/users", {
        method: "POST",
        body: { name: fd.get("name"), email: fd.get("email"), reg_number: fd.get("reg_number"), role: fd.get("role") },
      });
      state.users = await api("/users");
      state.actorId = u.id;
      state.focusUserId = u.id;
      localStorage.setItem("klipps.actor", String(u.id));
      renderActorPicker();
      toast(`Profile created for ${u.name}.`);
      await routeFromHash();
    } catch (ex) {
      err.textContent = ex.message;
      err.hidden = false;
      submitButton.disabled = false;
    }
  };

  view().querySelectorAll("[data-face]").forEach((input) => {
    input.onchange = async () => {
      const file = input.files[0];
      if (!file) return;
      const userId = input.dataset.face;
      const form = new FormData();
      form.append("photo", file);
      form.append("actor_user_id", String(state.actorId));
      try {
        await api(`/users/${userId}/face`, { method: "POST", form });
        state.users = await api("/users");
        renderActorPicker();
        toast("Face photo saved.");
        await routeFromHash();
      } catch (ex) {
        toast(ex.message, true);
      }
    };
  });

  const peopleSearch = $("#people-search");
  if (peopleSearch) {
    const applyPeopleFilter = () => {
      const query = peopleSearch.value.trim().toLowerCase();
      state.peopleQuery = peopleSearch.value;
      let visible = 0;
      view().querySelectorAll(".people-table tbody tr").forEach((row) => {
        const matches = !query || row.dataset.search.includes(query);
        row.hidden = !matches;
        if (matches) visible += 1;
      });
      const empty = $("#people-filter-empty");
      if (empty) empty.hidden = visible !== 0;
    };
    peopleSearch.oninput = applyPeopleFilter;
    applyPeopleFilter();
  }
}

/* ---------- Courses ---------- */

async function renderCourses() {
  const me = actor();
  const students = state.users.filter((u) => u.role === "student");
  const showCourseSearch = state.courses.length > 5;

  const cards = state.courses.map((c) => {
    const mine = me && me.role === "lecturer" && Number(c.lecturer_id) === me.id;
    const enrolled = c.enrolled_student_ids || [];
    const repIds = c.course_rep_student_ids || [];
    const enrollable = students.filter((s) => !enrolled.includes(s.id));
    const assignable = students.filter((s) => enrolled.includes(s.id) && !repIds.includes(s.id));
    const searchText = [c.code, c.title, c.lecturer_name].join(" ").toLowerCase();
    return `
    <article class="card course-admin-card" data-search="${esc(searchText)}">
      <div class="course-card-heading">
        <div><p class="eyebrow">${esc(c.code)}</p><h3>${esc(c.title)}</h3><span class="course-owner">Lecturer: ${esc(c.lecturer_name)}</span></div>
        <div class="course-card-actions">
          <span class="status-pill status-neutral">${enrolled.length} ${enrolled.length === 1 ? "student" : "students"}</span>
          ${mine ? `<button class="text-button" data-edit-course="${esc(c.id)}">Edit</button>` : ""}
          ${mine ? `<button class="text-button danger" data-delete-course="${esc(c.id)}">Delete</button>` : ""}
        </div>
      </div>
      ${mine ? `<form class="course-edit-panel form-grid" data-edit-form="${esc(c.id)}" hidden>
        <div class="field"><label for="ce-code-${esc(c.id)}">Course code</label><input id="ce-code-${esc(c.id)}" name="code" value="${esc(c.code)}" required maxlength="30"></div>
        <div class="field"><label for="ce-title-${esc(c.id)}">Course title</label><input id="ce-title-${esc(c.id)}" name="title" value="${esc(c.title)}" required maxlength="120"></div>
        <div class="edit-actions field-wide">
          <button class="btn btn-primary btn-small" type="submit">Save changes</button>
          <button class="btn btn-secondary btn-small" type="button" data-edit-cancel="${esc(c.id)}">Cancel</button>
          <p class="error-text" data-edit-error hidden></p>
        </div>
      </form>` : ""}
      <div class="course-card-content">
        <div class="roster-section">
          <div class="subsection-heading"><h4>Enrolled students</h4><span>${enrolled.length}</span></div>
          ${enrolled.length ? `<div class="tag-list">${enrolled.map((id) => `<span class="person-tag">${esc(userName(id))}${mine ? `<button class="tag-remove" data-unenroll="${esc(c.id)}:${esc(id)}" aria-label="Unenroll ${esc(userName(id))} from ${esc(c.code)}">×</button>` : ""}</span>`).join("")}</div>` : `<p class="muted">No students enrolled yet.</p>`}
          ${mine && enrollable.length ? `<div class="inline-action">
            <label class="sr-only" for="enroll-${esc(c.id)}">Choose a student to enroll in ${esc(c.code)}</label>
            <select id="enroll-${esc(c.id)}">${enrollable.map((s) => `<option value="${esc(s.id)}">${esc(s.name)} · ${esc(s.reg_number)}</option>`).join("")}</select>
            <button class="btn btn-secondary btn-small" data-enroll="${esc(c.id)}">Enroll student</button>
          </div>` : ""}
        </div>
        <div class="roster-section">
          <div class="subsection-heading"><h4>Course representatives</h4><span>${repIds.length}</span></div>
          ${repIds.length ? `<div class="tag-list">${repIds.map((id) => `<span class="person-tag rep-tag">${esc(userName(id))}${mine ? `<button class="tag-remove" data-unrep="${esc(c.id)}:${esc(id)}" aria-label="Remove ${esc(userName(id))} as representative">×</button>` : ""}</span>`).join("")}</div>` : `<p class="muted">No representative assigned.</p>`}
          ${mine && assignable.length ? `<div class="inline-action">
            <label class="sr-only" for="rep-${esc(c.id)}">Choose an enrolled student to represent ${esc(c.code)}</label>
            <select id="rep-${esc(c.id)}">${assignable.map((s) => `<option value="${esc(s.id)}">${esc(s.name)} · ${esc(s.reg_number)}</option>`).join("")}</select>
            <button class="btn btn-secondary btn-small" data-rep="${esc(c.id)}">Assign representative</button>
          </div>` : mine && !enrolled.length ? `<p class="form-hint">Enroll a student before assigning a representative.</p>` : ""}
        </div>
      </div>
    </article>`;
  }).join("");

  view().innerHTML = `<section class="page-intro"><p class="eyebrow">COURSES</p><h2>Course setup</h2><p>Lecturers create a course, add its students, then assign one of them as course representative.</p></section>
    ${showCourseSearch ? `<div class="list-search">
      <label class="sr-only" for="course-search">Search courses</label>
      <input id="course-search" type="search" placeholder="Search course code, title or lecturer" value="${esc(state.coursesQuery)}">
    </div>` : ""}
    ${me && me.role === "lecturer" ? `
    <section class="card create-course-card">
      <p class="eyebrow">LECTURER ACTION</p><h3>Create a course</h3>
      <form id="course-form" class="form-grid">
        <div class="field"><label for="cf-code">Course code</label><input id="cf-code" name="code" required maxlength="30" placeholder="CSC101"></div>
        <div class="field"><label for="cf-title">Course title</label><input id="cf-title" name="title" required maxlength="120" placeholder="Introduction to computer science"></div>
        <div class="field-wide"><button class="btn btn-primary" type="submit">Create course</button></div>
      </form>
      <p class="error-text" id="course-error" role="alert" hidden></p>
    </section>` : `<div class="prototype-note"><strong>Lecturer controls:</strong> course enrollment and representative assignment are available when the prototype identity is a lecturer.</div>`}
    <section class="section-block"><div class="section-heading"><div><p class="eyebrow">COURSE CATALOGUE</p><h3>Courses</h3></div><span class="status-pill status-neutral">${state.courses.length} total</span></div>
      ${state.courses.length ? `<div class="course-admin-list">${cards}</div>` : `<div class="empty-state"><strong>No courses yet</strong><p>${me?.role === "lecturer" ? "Create a course above, then enroll students." : "A lecturer needs to create a course before attendance can be recorded."}</p></div>`}
      ${showCourseSearch ? `<p class="muted list-filter-empty" id="course-filter-empty" hidden>No courses match that search.</p>` : ""}
    </section>`;

  const courseForm = $("#course-form");
  if (courseForm) {
    courseForm.onsubmit = async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      const err = $("#course-error");
      err.hidden = true;
      const submitButton = e.target.querySelector('button[type="submit"]');
      submitButton.disabled = true;
      try {
        await api("/courses", {
          method: "POST",
          body: { lecturer_id: me.id, actor_user_id: me.id, code: fd.get("code"), title: fd.get("title") },
        });
        state.courses = await api("/courses");
        state.users = await api("/users");
        toast("Course created.");
        await routeFromHash();
      } catch (ex) {
        err.textContent = ex.message;
        err.hidden = false;
        submitButton.disabled = false;
      }
    };
  }

  view().querySelectorAll("[data-edit-course]").forEach((btn) => {
    btn.onclick = () => {
      const panel = view().querySelector(`[data-edit-form="${btn.dataset.editCourse}"]`);
      if (panel) panel.hidden = !panel.hidden;
    };
  });

  view().querySelectorAll("[data-edit-cancel]").forEach((btn) => {
    btn.onclick = () => {
      const panel = view().querySelector(`[data-edit-form="${btn.dataset.editCancel}"]`);
      if (panel) panel.hidden = true;
    };
  });

  view().querySelectorAll("[data-edit-form]").forEach((form) => {
    form.onsubmit = async (e) => {
      e.preventDefault();
      const fd = new FormData(form);
      const error = form.querySelector("[data-edit-error]");
      const submitButton = form.querySelector('button[type="submit"]');
      error.hidden = true;
      submitButton.disabled = true;
      try {
        await api(`/courses/${form.dataset.editForm}`, {
          method: "PATCH",
          body: { actor_user_id: me.id, code: fd.get("code"), title: fd.get("title") },
        });
        state.courses = await api("/courses");
        state.users = await api("/users");
        toast("Course updated.");
        await routeFromHash();
      } catch (ex) {
        error.textContent = ex.message;
        error.hidden = false;
        submitButton.disabled = false;
      }
    };
  });

  view().querySelectorAll("[data-enroll]").forEach((btn) => {
    btn.onclick = async () => {
      const courseId = btn.dataset.enroll;
      const sel = $(`#enroll-${courseId}`);
      btn.disabled = true;
      try {
        await api(`/courses/${courseId}/enrollments`, {
          method: "POST",
          body: { lecturer_id: me.id, actor_user_id: me.id, student_id: Number(sel.value) },
        });
        state.courses = await api("/courses");
        toast("Student enrolled.");
        await routeFromHash();
      } catch (ex) {
        toast(ex.message, true);
        btn.disabled = false;
      }
    };
  });

  view().querySelectorAll("[data-rep]").forEach((btn) => {
    btn.onclick = async () => {
      const courseId = btn.dataset.rep;
      const sel = $(`#rep-${courseId}`);
      btn.disabled = true;
      try {
        await api(`/lecturers/${me.id}/course-reps/${sel.value}`, {
          method: "POST",
          body: { course_id: Number(courseId), actor_user_id: me.id, is_course_rep: true },
        });
        state.courses = await api("/courses");
        state.users = await api("/users");
        renderActorPicker();
        toast("Course rep assigned.");
        await routeFromHash();
      } catch (ex) {
        toast(ex.message, true);
        btn.disabled = false;
      }
    };
  });

  view().querySelectorAll("[data-unrep]").forEach((btn) => {
    btn.onclick = async () => {
      const [courseId, studentId] = btn.dataset.unrep.split(":").map(Number);
      if (!confirm(`Remove ${userName(studentId)} as course representative?`)) return;
      btn.disabled = true;
      try {
        await api(`/lecturers/${me.id}/course-reps/${studentId}`, {
          method: "POST",
          body: { course_id: courseId, actor_user_id: me.id, is_course_rep: false },
        });
        state.courses = await api("/courses");
        state.users = await api("/users");
        renderActorPicker();
        toast("Representative removed.");
        await routeFromHash();
      } catch (ex) {
        toast(ex.message, true);
        btn.disabled = false;
      }
    };
  });

  view().querySelectorAll("[data-unenroll]").forEach((btn) => {
    btn.onclick = async () => {
      const [courseId, studentId] = btn.dataset.unenroll.split(":").map(Number);
      if (!confirm(`Unenroll ${userName(studentId)}? Any representative role in this course is removed too.`)) return;
      btn.disabled = true;
      try {
        await api(`/courses/${courseId}/enrollments/${studentId}?lecturer_id=${me.id}&actor_user_id=${me.id}`, { method: "DELETE" });
        state.courses = await api("/courses");
        state.users = await api("/users");
        renderActorPicker();
        toast("Student unenrolled.");
        await routeFromHash();
      } catch (ex) {
        toast(ex.message, true);
        btn.disabled = false;
      }
    };
  });

  view().querySelectorAll("[data-delete-course]").forEach((btn) => {
    btn.onclick = async () => {
      const course = state.courses.find((c) => c.id === Number(btn.dataset.deleteCourse));
      if (!course) return;
      if (!confirm(`Delete ${course.code} ${course.title}? Its draft sessions and records are deleted too. Courses with submitted attendance cannot be deleted.`)) return;
      btn.disabled = true;
      try {
        await api(`/courses/${course.id}?actor_user_id=${me.id}`, { method: "DELETE" });
        state.courses = await api("/courses");
        state.users = await api("/users");
        renderActorPicker();
        toast("Course deleted.");
        await routeFromHash();
      } catch (ex) {
        toast(ex.message, true);
        btn.disabled = false;
      }
    };
  });

  const courseSearch = $("#course-search");
  if (courseSearch) {
    const applyCourseFilter = () => {
      const query = courseSearch.value.trim().toLowerCase();
      state.coursesQuery = courseSearch.value;
      let visible = 0;
      view().querySelectorAll(".course-admin-card").forEach((card) => {
        const matches = !query || card.dataset.search.includes(query);
        card.hidden = !matches;
        if (matches) visible += 1;
      });
      const empty = $("#course-filter-empty");
      if (empty) empty.hidden = visible !== 0;
    };
    courseSearch.oninput = applyCourseFilter;
    applyCourseFilter();
  }
}

/* ---------- Lecturer inbox ---------- */

async function renderSubmissions() {
  const me = actor();
  if (!me || me.role !== "lecturer") {
    view().innerHTML = `<div class="empty-state"><strong>Lecturer inbox</strong><p>Switch the prototype identity to a lecturer to review submitted attendance.</p></div>`;
    return;
  }
  let sessions;
  try {
    sessions = await api(`/lecturers/${me.id}/sessions?status=submitted&actor_user_id=${me.id}`);
  } catch (err) {
    view().innerHTML = `<div class="sheet"><p class="error-text">${esc(err.message)}</p></div>`;
    return;
  }
  if (state.route.view !== "inbox" || state.route.sessionId) return;
  view().innerHTML = `<section class="page-intro"><p class="eyebrow">LECTURER INBOX</p><h2>Submitted attendance</h2><p>Review the final attendance records sent by course representatives.</p></section>
    <section class="card inbox-list">
    <div class="section-heading"><div><p class="eyebrow">SUBMISSIONS</p><h3>Attendance received</h3></div><span class="status-pill status-neutral">${sessions.length} total</span></div>
    ${sessions.length ? sessions.map((s) => `
      <button class="ledger-row" data-session="${esc(s.id)}">
        <span class="ledger-date">${esc(formatDate(s.session_date))}</span>
        <span class="ledger-row-main">
          <span class="ledger-title">${esc(s.course_name || s.course_title || "Register")}</span>
          <span class="ledger-sub">${esc(s.course_code || "")} · ${esc(s.course_title || "")} · submitted by ${esc(userName(s.created_by))}</span>
        </span>
        ${stamp(s.status)}
        ${countsLine(s.records)}
      </button>`).join("") : `<div class="empty-state"><strong>No submissions yet</strong><p>Submitted attendance from your course representatives will appear here.</p></div>`}
  </section>`;
  view().querySelectorAll(".ledger-row").forEach((b) => {
    b.onclick = () => navigate(`#/inbox/session/${b.dataset.session}`);
  });
}

boot().catch((err) => {
  view().innerHTML = `<div class="sheet"><p class="error-text" role="alert">${esc(err.message)}</p></div>`;
});
