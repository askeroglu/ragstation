import { adminJobDeleteUrl, adminJobUrl, adminJobsBulkDeleteUrl, adminJobsListUrl, adminMutationRequest, apiRequest, normalizeError } from "../api.js";
import { canAdminAction } from "../auth.js";
import { confirmDialog } from "../dialog.js";
import { appendText, clearNode, createBadge, createButton, createCopyButton, createEl, formatCount, formatDateTime, formatDurationSeconds, formatRelativeTime, formatTime, getStatusColor, renderErrorBox, setButtonLoading, shortId, showErrorToast, showToast } from "../dom.js";
import { formatJobCounts, watchJob } from "../jobWatch.js";
import { recordRoute } from "../router.js";
import { API, JOB_LIST_LIMIT, elements, state } from "../state.js";
import { collectionNameById, loadCollections } from "./collections.js";
import { providerName } from "./editor.js";
import { confirmAndReindex, updateReadinessTab } from "./inspector.js";

/** A row of the jobs table: the job as the server returned it, plus the collection's display name. */
export function toJobRow(job, collection) {
    if (!job?.id) return null;
    return {
        ...job,
        collectionDisplayName: collection?.displayName ?? collectionNameById(job.collectionId) ?? null,
    };
}

/** How the job builds, as the server reports it (mode, full reason, reuse counts); null before the build decided. */
export function jobModeText(job) {
    if (job?.mode === "incremental") {
        return `Incremental: reused ${formatCount(job.reusedFileCount ?? 0)} files / ${formatCount(job.reusedChunkCount ?? 0)} chunks`;
    }
    if (job?.mode === "full") return `Full rebuild (${job.fullReason ?? "unknown reason"})`;
    return null;
}

/** Who started the job, as a label: the folder check, the system, or the user's name; null when the server did not record it (older jobs). */
export function jobStartedByLabel(job) {
    const by = typeof job?.requestedBy === "string" ? job.requestedBy.trim() : "";
    if (!by) return null;
    if (by === "system:folder-scan") return "Folder check";
    if (by === "system" || by.startsWith("system:")) return "System";
    return by;
}

/** "1 added, 1 removed, 3 unchanged" (zero parts left out), "No file changes" when nothing differs; null when the server does not know. */
export function jobChangesText(job) {
    const changes = job?.changes;
    if (!changes || typeof changes !== "object") return null;
    const count = (key) => (Number.isFinite(changes[key]) ? changes[key] : 0);
    const parts = ["added", "changed", "removed", "unchanged"]
        .filter((key) => count(key) > 0)
        .map((key) => `${formatCount(count(key))} ${key}`);
    if (count("added") + count("changed") + count("removed") === 0) {
        return count("unchanged") > 0 ? `No file changes (${formatCount(count("unchanged"))} unchanged)` : "No file changes";
    }
    return parts.join(", ");
}

/** The file names behind a job's changes: [{ label, names, more }] for the kinds that have any; `more` = files not listed (counts are complete, lists are capped). */
export function jobChangeFileGroups(job) {
    const changes = job?.changes;
    if (!changes || typeof changes !== "object") return [];
    return [["Added", "added", "addedFiles"], ["Changed", "changed", "changedFiles"], ["Removed", "removed", "removedFiles"]]
        .map(([label, countKey, listKey]) => {
            const names = Array.isArray(changes[listKey]) ? changes[listKey].filter((name) => typeof name === "string") : [];
            const total = Number.isFinite(changes[countKey]) ? changes[countKey] : names.length;
            return { label, names, more: Math.max(0, total - names.length) };
        })
        .filter((group) => group.names.length > 0 || group.more > 0);
}

/** What a running job is doing right now, as the server reports it ("Embedding chunks (296 of 481) · 61%"); null otherwise. */
export function jobProgressText(job) {
    if (job?.status !== "running" || !job.progress) return null;
    const percent = Number.isFinite(job.progress.percent) ? `${job.progress.percent}%` : null;
    return [job.progress.message, percent].filter(Boolean).join(" · ") || null;
}

/** A finished-badly job whose collection can be re-indexed from here: the server says the collection exists and this is its newest job. */
export function canReindexFromJob(job) {
    return job?.status === "failed"
        && job.collectionExists === true
        && job.isLatestForCollection === true
        && canAdminAction("reindexCollection");
}

const REINDEX_FROM_JOB_TITLE = "Re-index this collection with its current settings (does not repeat the old job)";

function createReindexFromJobButton(job, className) {
    const button = createButton("Re-index collection", className, async () => {
        setButtonLoading(button, true, "Starting...");
        try {
            // The same flow as the inspector's Re-index button: validation, confirm dialog, "Rebuild everything".
            await confirmAndReindex({
                id: job.collectionId,
                displayName: job.collectionDisplayName || collectionNameById(job.collectionId) || job.collectionId,
            });
        } finally {
            setButtonLoading(button, false);
        }
        // A finished job's detail is not polled: load it again, so the server's isLatestForCollection hides the button.
        if (state.jobDetailId === job.id) await openJobDetail(job.id, { quiet: true });
    }, { title: REINDEX_FROM_JOB_TITLE });
    return button;
}

export async function deleteJob(jobId) {
    if (!canAdminAction("deleteJob")) {
        showToast("Your role cannot remove jobs.", "error");
        return;
    }
    if (state.selectedJobIds.size > 0 && state.selectedJobIds.has(jobId)) {
        await removeSelectedJobs();
        return;
    }

    const confirmed = await confirmDialog({
        title: "Remove this job from the list?",
        message: "Only the job record is removed; the collection and its index stay as they are.",
        confirmLabel: "Remove",
    });
    if (!confirmed) return;

    try {
        await adminMutationRequest(adminJobDeleteUrl(jobId), { method: "DELETE" });
        dropJobsFromList([jobId]);
        showToast("Job removed.", "success");
    } catch (error) {
        if (normalizeError(error).status === 404) showToast(normalizeError(error).message, "info");
        else showErrorToast(error, "Remove failed");
    }
    resetJobPagination();
    await loadJobs({ cursor: null });
}

export function isTerminalJobStatus(status) {
    return ["succeeded", "failed", "cancelled"].includes(status);
}

export function getVisibleSelectableJobIds(jobs = getJobViewRows()) {
    return jobs
        .filter((job) => job?.id && isTerminalJobStatus(job.status))
        .map((job) => job.id);
}

export function pruneSelectedJobIds(jobIds = getVisibleSelectableJobIds()) {
    const visibleIds = new Set(jobIds);
    let changed = false;
    for (const jobId of [...state.selectedJobIds]) {
        if (!visibleIds.has(jobId)) {
            state.selectedJobIds.delete(jobId);
            changed = true;
        }
    }
    return changed;
}

export function updateJobSelectionControls(jobs = getJobViewRows()) {
    const selectableJobIds = getVisibleSelectableJobIds(jobs);
    pruneSelectedJobIds(selectableJobIds);
    const selectableSet = new Set(selectableJobIds);
    const selectedCount = [...state.selectedJobIds].filter((jobId) => selectableSet.has(jobId)).length;
    const hasSelectableJobs = selectableJobIds.length > 0;
    const allSelected = hasSelectableJobs && selectedCount === selectableJobIds.length;

    if (elements.jobsBulkActionBar) {
        elements.jobsBulkActionBar.classList.toggle("hidden", !hasSelectableJobs || !canAdminAction("bulkDeleteJobs"));
    }
    if (elements.jobsBulkSelectionCount) {
        elements.jobsBulkSelectionCount.textContent = selectedCount === 0
            ? `${selectableJobIds.length} finished job${selectableJobIds.length === 1 ? "" : "s"} on this page`
            : selectedCount === 1
                ? "1 job selected"
                : `${selectedCount} jobs selected`;
    }
    if (elements.jobsBulkRemove) {
        elements.jobsBulkRemove.disabled = selectedCount === 0 || state.isLoading.jobs || !canAdminAction("bulkDeleteJobs");
        elements.jobsBulkRemove.textContent = selectedCount === 0 ? "Select jobs to remove" : "Remove selected";
        if (!canAdminAction("bulkDeleteJobs")) {
            elements.jobsBulkRemove.title = "Your role cannot remove jobs.";
        } else {
            elements.jobsBulkRemove.removeAttribute("title");
        }
    }
    if (elements.jobsSelectAll) {
        elements.jobsSelectAll.disabled = !hasSelectableJobs || state.isLoading.jobs;
        elements.jobsSelectAll.checked = allSelected;
        elements.jobsSelectAll.indeterminate = selectedCount > 0 && !allSelected;
    }
}

export function clearJobSelection({ render = true } = {}) {
    state.selectedJobIds.clear();
    if (render) renderJobs();
    else updateJobSelectionControls();
}

export async function removeSelectedJobs() {
    if (!canAdminAction("bulkDeleteJobs")) {
        showToast("Your role cannot remove jobs.", "error");
        return;
    }

    const jobIds = getVisibleSelectableJobIds().filter((jobId) => state.selectedJobIds.has(jobId));
    if (jobIds.length === 0) {
        showToast("Select one or more finished jobs to remove.", "info");
        return;
    }
    const confirmed = await confirmDialog({
        title: `Remove ${jobIds.length} job${jobIds.length === 1 ? "" : "s"} from the list?`,
        message: "Only the job records are removed; collections and their indexes stay as they are.",
        confirmLabel: "Remove",
    });
    if (!confirmed) return;

    try {
        await adminMutationRequest(adminJobsBulkDeleteUrl(), {
            method: "POST",
            body: JSON.stringify({ jobIds }),
        });
        showToast(`${jobIds.length} job${jobIds.length === 1 ? "" : "s"} removed.`, "success");
    } catch (error) {
        if (normalizeError(error).status === 404) showToast("One or more selected jobs were already removed.", "info");
        else showErrorToast(error, "Bulk remove failed");
    }
    clearJobSelection({ render: false });
    resetJobPagination();
    await loadJobs({ cursor: null });
}

export function getJobViewRows() {
    // The server filters by status (GET /v1/admin/jobs?status=...).
    return state.jobList;
}

export function getJobViewEmptyMessage() {
    if (state.jobListError) {
        return `Could not load jobs: ${normalizeError(state.jobListError).message}`;
    }
    if (!state.jobListLoadedAt) {
        return "Loading jobs...";
    }
    if (state.jobListStatusFilter !== "all") {
        return `No ${state.jobListStatusFilter} jobs.`;
    }
    return "No jobs yet. Re-indexing a collection creates one.";
}

/** When a refresh failed but an older list is still shown, say so and when that list was loaded. */
export function renderJobListNotice() {
    const notice = elements.jobsListNotice;
    if (!notice) return;
    const stale = Boolean(state.jobListError) && state.jobList.length > 0;
    notice.classList.toggle("hidden", !stale);
    notice.textContent = stale
        ? `Could not refresh the job list (${normalizeError(state.jobListError).message}). Showing the list loaded at ${formatDateTime(state.jobListLoadedAt)}.`
        : "";
}

export function updateJobPaginationControls() {
    if (elements.jobsPrevPage) {
        elements.jobsPrevPage.disabled = state.jobListCursorStack.length === 0 || state.isLoading.jobs;
    }
    if (elements.jobsNextPage) {
        elements.jobsNextPage.disabled = !state.jobListNextCursor || state.isLoading.jobs;
    }
    if (elements.jobsPageInfo) {
        elements.jobsPageInfo.textContent = `Page ${state.jobListCursorStack.length + 1}`;
    }
    if (elements.jobsRefreshList) {
        setButtonLoading(elements.jobsRefreshList, state.isLoading.jobs, "Refreshing...");
    }
    if (elements.jobsStatusFilter) {
        elements.jobsStatusFilter.disabled = state.isLoading.jobs;
        elements.jobsStatusFilter.value = state.jobListStatusFilter;
    }
}

export function resetJobPagination() {
    state.jobListCursor = null;
    state.jobListCursorStack = [];
}

/**
 * Loads one page of GET /v1/admin/jobs. `quiet` (background refresh) shows no toast; a failure keeps the
 * previous page on screen with a notice saying when it was loaded.
 */
let jobsRerun = null;

export async function loadJobs(options = {}) {
    // A request while one is running is not dropped: it runs right after with the latest options.
    if (state.isLoading.jobs) {
        jobsRerun = { ...(jobsRerun || {}), ...options, quiet: Boolean(jobsRerun ? jobsRerun.quiet && options.quiet : options.quiet) };
        return;
    }
    const quiet = Boolean(options.quiet);
    const before = JSON.stringify([state.jobList, state.jobListError ? normalizeError(state.jobListError).message : null, state.jobListNextCursor]);
    state.isLoading.jobs = true;
    // A background refresh shows no loading state (the Refresh button and the filter stay as they are).
    if (!quiet) updateJobPaginationControls();
    const cursor = options.cursor !== undefined ? options.cursor : state.jobListCursor;
    state.jobListCursor = cursor || null;
    try {
        const data = await apiRequest(adminJobsListUrl({
            status: state.jobListStatusFilter,
            cursor,
            limit: JOB_LIST_LIMIT,
        }));
        const jobs = Array.isArray(data?.jobs) ? data.jobs : [];
        state.jobList = jobs.map((entry) => toJobRow(entry?.job, entry?.collection)).filter(Boolean);
        // Running jobs seen here are followed too, so their end is announced wherever the user is.
        state.jobList.forEach((job) => watchJob(job, job.collectionDisplayName));
        state.jobListError = null;
        state.jobListNextCursor = data?.nextCursor || null;
        state.jobListLoadedAt = new Date().toISOString();
    } catch (error) {
        state.jobListError = error;
        state.jobListNextCursor = null;
        if (!options.quiet) showErrorToast(error, "Failed to load jobs");
    } finally {
        state.isLoading.jobs = false;
        const changed = JSON.stringify([state.jobList, state.jobListError ? normalizeError(state.jobListError).message : null, state.jobListNextCursor]) !== before;
        if (!quiet || changed) renderJobs();
        updateJobPaginationControls();
        if (jobsRerun) {
            const next = jobsRerun;
            jobsRerun = null;
            void loadJobs(next);
        }
    }
}

export async function refreshJobsList() {
    await loadJobs({ cursor: state.jobListCursor });
}

export async function goToNextJobsPage() {
    if (!state.jobListNextCursor || state.isLoading.jobs) return;
    state.jobListCursorStack.push(state.jobListCursor || null);
    state.jobListCursor = state.jobListNextCursor;
    await loadJobs({ cursor: state.jobListCursor });
}

export async function goToPreviousJobsPage() {
    if (state.jobListCursorStack.length === 0 || state.isLoading.jobs) return;
    const previousCursor = state.jobListCursorStack.pop() || null;
    state.jobListCursor = previousCursor;
    await loadJobs({ cursor: previousCursor });
}

export async function changeJobsStatusFilter(value) {
    const nextFilter = value || "all";
    if (state.jobListStatusFilter === nextFilter && state.jobListCursorStack.length === 0 && state.jobListCursor === null) {
        return loadJobs({ cursor: null });
    }

    state.jobListStatusFilter = nextFilter;
    resetJobPagination();
    if (elements.jobsStatusFilter) {
        elements.jobsStatusFilter.value = nextFilter;
    }
    recordRoute();
    await loadJobs({ cursor: null });
}

export async function cancelJob(jobId) {
    if (!canAdminAction("cancelJob")) {
        showToast("Your role cannot cancel jobs.", "error");
        return;
    }
    const confirmed = await confirmDialog({
        title: "Cancel this job?",
        message: "Indexing stops; the collection keeps serving its previous index.",
        confirmLabel: "Cancel job",
        cancelLabel: "Keep running",
        danger: true,
    });
    if (!confirmed) return;
    try {
        await adminMutationRequest(`${API.admin}/jobs/${jobId}/cancel`, { method: "POST" });
        showToast("Job cancellation requested.", "success");
        await loadJobs();
        await loadCollections();
        if (state.selectedCollection) await updateReadinessTab();
    } catch (error) {
        showErrorToast(error, "Cancel failed");
        await loadJobs();
    }
}

/** Drops jobs the server just deleted from the page on screen, before the list reloads. */
export function dropJobsFromList(jobIds) {
    const ids = new Set((jobIds || []).filter(Boolean));
    state.jobList = state.jobList.filter((job) => !ids.has(job.id));
    for (const jobId of ids) state.selectedJobIds.delete(jobId);
    renderJobs();
}

export function appendCell(row, className, content) {
    const cell = createEl("td", `px-4 py-4 align-top text-xs ${className || ""}`);
    if (content instanceof Node) cell.appendChild(content);
    else appendText(cell, content);
    row.appendChild(cell);
    return cell;
}

export function renderJobs() {
    const tbody = elements.jobsTableBody;
    clearNode(tbody);
    const jobs = getJobViewRows();
    pruneSelectedJobIds(getVisibleSelectableJobIds(jobs));

    renderJobListNotice();

    if (jobs.length === 0) {
        const row = createEl("tr");
        const cell = createEl("td", "px-6 py-12 text-center text-slate-500 italic");
        cell.colSpan = 9;
        cell.appendChild(createEl("div", "", getJobViewEmptyMessage()));
        if (state.jobListError) {
            cell.appendChild(createButton("Try again", "mt-3 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold not-italic text-slate-700 hover:bg-slate-50", () => loadJobs()));
        }
        row.appendChild(cell);
        tbody.appendChild(row);
        return;
    }

    jobs.forEach((job) => {
        const isSelectable = isTerminalJobStatus(job.status);
        const isSelected = state.selectedJobIds.has(job.id) && isSelectable;
        const canCancelJob = canAdminAction("cancelJob");
        const canDeleteJob = canAdminAction("deleteJob");
        const row = createEl("tr", isSelected ? "group bg-indigo-50 hover:bg-slate-50" : "group hover:bg-slate-50");

        const selectionCell = createEl("td", "px-4 py-4 align-top");
        const checkbox = createEl("input", "h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500 disabled:cursor-not-allowed");
        checkbox.type = "checkbox";
        checkbox.disabled = !isSelectable || state.isLoading.jobs;
        checkbox.checked = isSelected;
        checkbox.title = isSelectable ? "Select this job" : "Only finished jobs can be removed";
        checkbox.setAttribute("aria-label", `Select job ${shortId(job.id)}`);
        checkbox.addEventListener("change", () => {
            if (checkbox.checked) {
                state.selectedJobIds.add(job.id);
            } else {
                state.selectedJobIds.delete(job.id);
            }
            renderJobs();
        });
        selectionCell.appendChild(checkbox);
        row.appendChild(selectionCell);

        const idNode = createEl("span", "whitespace-nowrap font-mono text-slate-700");
        idNode.title = job.id;
        appendText(idNode, shortId(job.id));
        const idCell = createEl("span", "inline-flex items-center gap-1.5 whitespace-nowrap");
        idCell.appendChild(idNode);
        idCell.appendChild(createCopyButton(job.id, "job id"));
        appendCell(row, "", idCell);

        const collectionNode = createEl("div", "space-y-1");
        collectionNode.appendChild(createEl("div", "font-semibold text-slate-700 break-all-words", job.collectionDisplayName || "-"));
        collectionNode.appendChild(createEl("div", "font-mono text-[11px] text-slate-500 break-all-words", job.collectionId || "-"));
        appendCell(row, "", collectionNode);

        const statusNode = createEl("div", "space-y-1");
        statusNode.appendChild(createBadge(job.status, getStatusColor(job.status)));
        // Waiting for a free index slot: the place and the message come from the server.
        if (job.queuePosition) {
            statusNode.appendChild(createEl("div", "text-[11px] text-slate-500", `Queue position ${job.queuePosition}`));
            if (job.progress?.message) statusNode.appendChild(createEl("div", "text-[11px] text-slate-500", job.progress.message));
        }
        // A running job's step and percent; a finished one's build mode (incremental or full, with the reason).
        const statusDetail = jobProgressText(job) ?? jobModeText(job);
        if (statusDetail && !job.queuePosition) statusNode.appendChild(createEl("div", "text-[11px] text-slate-500", statusDetail));
        const startedBy = jobStartedByLabel(job);
        if (startedBy) statusNode.appendChild(createEl("div", "text-[11px] text-slate-500", `Started by ${startedBy}`));
        const changesText = jobChangesText(job);
        if (changesText) statusNode.appendChild(createEl("div", "text-[11px] text-slate-500", changesText));
        appendCell(row, "", statusNode);

        const target = createEl("div", "space-y-1 break-all-words text-slate-600");
        target.appendChild(createEl("div", "", `Version: ${job.targetVersion || "-"}`));
        target.appendChild(createEl("div", "", `Embedding: ${providerName(job.targetEmbeddingProvider)}, ${job.targetEmbeddingModel || "-"}`));
        appendCell(row, "", target);

        const counts = createEl("div", "space-y-1 text-slate-600");
        counts.appendChild(createEl("div", "", `Files: ${formatCount(job.indexedFileCount ?? job.progress?.indexedFileCount)}`));
        counts.appendChild(createEl("div", "", `Chunks: ${formatCount(job.chunkCount ?? job.progress?.chunkCount)}`));
        appendCell(row, "", counts);

        const times = createEl("div", "space-y-1 text-slate-600");
        // At a glance the age is what one scans for ("finished 3 min ago"); the exact timestamp stays a hover
        // away, and the duration — the answer the four timestamps never gave directly — is computed.
        const timeLine = (label, value) => {
            const line = createEl("div", "", `${label}: ${formatRelativeTime(value)}`);
            if (value) line.title = formatDateTime(value);
            return line;
        };
        times.appendChild(timeLine("Created", job.createdAt));
        times.appendChild(timeLine("Started", job.startedAt));
        times.appendChild(timeLine("Updated", job.updatedAt));
        times.appendChild(timeLine("Finished", job.finishedAt));
        if (job.startedAt && job.finishedAt) {
            const seconds = (new Date(job.finishedAt).getTime() - new Date(job.startedAt).getTime()) / 1000;
            if (seconds >= 0) times.appendChild(createEl("div", "font-medium", `Duration: ${formatDurationSeconds(seconds)}`));
        }
        appendCell(row, "", times);

        appendCell(row, "max-w-xs break-all-words text-rose-600", job.error || "-");

        const actions = createEl("div", "flex flex-wrap justify-end gap-2");
        actions.appendChild(createButton("Details", "text-xs font-medium text-indigo-600 hover:text-indigo-800", () => openJobDetail(job.id), { title: "Show this job's steps" }));
        if (canReindexFromJob(job)) {
            actions.appendChild(createReindexFromJobButton(job, "text-xs font-medium text-indigo-600 hover:text-indigo-800"));
        }
        if ((job.status === "queued" || job.status === "running") && canCancelJob) {
            actions.appendChild(createButton("Cancel", "text-xs font-medium text-rose-600 hover:text-rose-800", () => cancelJob(job.id), { title: "Cancel this job" }));
        }
        if (isTerminalJobStatus(job.status) && canDeleteJob) {
            actions.appendChild(createButton("Remove", "text-xs font-medium text-slate-500 hover:text-slate-700", () => deleteJob(job.id), { title: "Remove this finished job from the list" }));
        }
        if (!canCancelJob && !canDeleteJob) {
            actions.appendChild(createEl("span", "text-xs text-slate-500", "Read-only role"));
        }
        // The actions stay in view when the table scrolls sideways on a narrow screen.
        // Opaque (it covers the cells scrolled under it) and in the row's colour: selected, hovered or plain.
        appendCell(row, `sticky right-0 ${isSelected ? "bg-indigo-50" : "bg-white"} group-hover:bg-slate-50 text-right shadow-[-8px_0_8px_-8px_rgba(15,23,42,0.15)]`, actions);
        tbody.appendChild(row);
    });

    updateJobSelectionControls(jobs);
}

/** Shows one job and its events (#/jobs/<id>). `quiet`: a background refresh, redrawn only when it changed. */
export async function openJobDetail(jobId, { quiet = false } = {}) {
    const changedJob = state.jobDetailId !== jobId;
    state.jobDetailId = jobId;
    elements.jobDetail?.classList.remove("hidden");
    if (changedJob) {
        state.jobDetail = null;
        renderJobDetail();
    }
    recordRoute();
    let next;
    try {
        const [jobData, eventsData] = await Promise.all([
            apiRequest(adminJobUrl(jobId)),
            apiRequest(`${API.admin}/jobs/${encodeURIComponent(jobId)}/events`),
        ]);
        next = { job: jobData?.job ?? null, events: Array.isArray(eventsData?.events) ? eventsData.events : [] };
        if (next.job && !isTerminalJobStatus(next.job.status)) watchJob(next.job, collectionNameById(next.job.collectionId));
    } catch (error) {
        next = { error };
    }
    if (state.jobDetailId !== jobId) return;
    const before = JSON.stringify(state.jobDetail);
    state.jobDetail = next;
    if (!quiet || JSON.stringify(next) !== before) renderJobDetail();
}

export function closeJobDetail() {
    state.jobDetailId = null;
    state.jobDetail = null;
    elements.jobDetail?.classList.add("hidden");
    recordRoute();
}

export function renderJobDetail() {
    if (!elements.jobDetailBody) return;
    clearNode(elements.jobDetailBody);
    const detail = state.jobDetail;
    const jobId = state.jobDetailId;
    elements.jobDetailTitle.textContent = `Job ${shortId(jobId || "")}`;
    elements.jobDetailSummary.textContent = "";
    if (!detail) {
        elements.jobDetailBody.appendChild(createEl("p", "text-sm text-slate-500 italic", "Loading the job..."));
        return;
    }
    if (detail.error) {
        renderErrorBox(elements.jobDetailBody, detail.error, "Could not load the job", { onRetry: () => openJobDetail(jobId) });
        return;
    }
    const job = detail.job;
    if (!job) return;
    const name = collectionNameById(job.collectionId) || job.collectionId;
    elements.jobDetailTitle.textContent = `Job ${shortId(job.id)} \u00b7 ${name}`;
    elements.jobDetailTitle.appendChild(createBadge(job.status, `ml-2 ${getStatusColor(job.status)}`));
    const counts = formatJobCounts(job.progress ?? job);
    elements.jobDetailSummary.textContent = [
        job.startedAt ? `Started ${formatDateTime(job.startedAt)}` : `Created ${formatDateTime(job.createdAt)}`,
        job.finishedAt ? `finished ${formatDateTime(job.finishedAt)}` : null,
        job.startedAt && job.finishedAt && (new Date(job.finishedAt).getTime() - new Date(job.startedAt).getTime()) >= 0
            ? `took ${formatDurationSeconds((new Date(job.finishedAt).getTime() - new Date(job.startedAt).getTime()) / 1000)}`
            : null,
        counts || null,
        jobProgressText(job),
        job.queuePosition ? `Queue position ${job.queuePosition}: ${job.progress?.message ?? "waiting for a free index slot"}` : null,
        job.progress?.updatedAt ? `Last update ${formatTime(job.progress.updatedAt)}` : null,
        jobModeText(job),
        jobStartedByLabel(job) ? `Started by ${jobStartedByLabel(job)}` : null,
        jobChangesText(job),
    ].filter(Boolean).join(" \u00b7 ");
    if (job.error) elements.jobDetailBody.appendChild(createEl("p", "mb-3 rounded-lg border border-rose-100 bg-rose-50 p-2 text-xs text-rose-700", job.error));
    if (canReindexFromJob(job)) {
        const reindexRow = createEl("div", "mb-3");
        reindexRow.appendChild(createReindexFromJobButton(job, "text-xs font-medium text-indigo-600 hover:text-indigo-800"));
        elements.jobDetailBody.appendChild(reindexRow);
    }

    // Which files the job found added, changed or removed (names from the server, capped; "and N more").
    const changeGroups = jobChangeFileGroups(job);
    if (changeGroups.length > 0) {
        const files = createEl("div", "mb-3 space-y-1 rounded-lg border border-slate-100 bg-slate-50 p-2 text-xs text-slate-700");
        changeGroups.forEach((group) => {
            const names = group.names.join(", ");
            const more = group.more > 0 ? `${names ? " " : ""}and ${formatCount(group.more)} more` : "";
            const line = createEl("p", "break-all-words");
            line.appendChild(createEl("span", "font-semibold", `${group.label}: `));
            appendText(line, `${names}${more}`);
            files.appendChild(line);
        });
        elements.jobDetailBody.appendChild(files);
    }

    const list = createEl("ol", "space-y-1 text-xs");
    if (detail.events.length === 0) list.appendChild(createEl("li", "text-slate-500 italic", "No events yet."));
    detail.events.forEach((event) => {
        const item = createEl("li", `flex gap-3 rounded border border-slate-100 px-2 py-1 ${event.level === "error" ? "bg-rose-50 text-rose-800" : event.level === "warning" ? "bg-amber-50 text-amber-800" : "bg-slate-50 text-slate-700"}`);
        item.appendChild(createEl("span", "shrink-0 font-mono text-slate-500", formatDateTime(event.createdAt)));
        const step = event.progress?.phase && event.progress?.phaseCount ? `Step ${event.progress.phase} of ${event.progress.phaseCount}: ` : "";
        item.appendChild(createEl("span", "break-all-words", `${step}${event.message}`));
        list.appendChild(item);
    });
    elements.jobDetailBody.appendChild(list);
}
