/* Shared renderer control policy. Contains no transport or automatic-resume path. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.bioalgoPauseControl = api;
})(typeof globalThis === 'object' ? globalThis : this, function () {
  'use strict';
  const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  const ID = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$/;
  const identity = i => i?.invocation_id || i?.id;
  function info(i) {
    const c = i?.pause_control;
    if (c == null) return { legacy: true, valid: true, unknownIds: [], relay: false, manual: false };
    const rows = i.unknown_external_calls;
    const valid = c.protocol_version === 2 && Number.isSafeInteger(c.pause_revision) && c.pause_revision >= 0 &&
      (c.pause_episode_id === null || typeof c.pause_episode_id === 'string' && UUID.test(c.pause_episode_id)) &&
      ['run', 'pause', 'discard'].includes(c.mode) && c.resume_policy === 'manual' &&
      c.holds && typeof c.holds === 'object' && !Array.isArray(c.holds) && Array.isArray(rows) &&
      rows.every(r => r && typeof r.request_id === 'string' && ID.test(r.request_id) && r.completion === 'unknown') &&
      Array.isArray(i.resume_blockers) && i.resume_blockers.every(r => r && typeof r.code === 'string');
    const unknownIds = valid ? [...new Set(rows.map(r => r.request_id))].sort() : [];
    return { legacy: false, valid: !!valid, revision: c.pause_revision, episode: c.pause_episode_id,
      mode: c.mode, relay: !!c.holds?.relay, manual: !!c.holds?.manual, unknownIds,
      hardBlockers: (Array.isArray(i.resume_blockers) ? i.resume_blockers : []).filter(r => !r || r.code !== 'unknown_confirmation_required') };
  }
  function describe(i) {
    if (!i) return { title: null, note: '' };
    const p = info(i), state = i.state;
    if (p.legacy) return { title: null, note: 'Legacy run without automatic relay-outage pause protection.' };
    if (!p.valid) return { title: 'Pause state unconfirmed', note: 'Resume information is incomplete. Refresh server status.' };
    if (p.mode === 'pause') return {
      title: p.relay ? (state === 'stopped' || state === 'paused' ? 'Relay disconnected · paused' : 'Relay disconnected · pausing') : null,
      note: (p.manual ? 'Manual pause is retained. ' : '') + 'Resume manually after reconnecting.' +
        (p.unknownIds.length ? 'There are ' + p.unknownIds.length + ' unknown request outcomes; acknowledgment is required before resuming.' : '')
    };
    return { title: null, note: i.model_config?.api_profile === 'openai-relay' ? 'Relay-outage pause enabled; resume manually after recovery.' : 'Resume manually after a pause.' };
  }
  function signature(i) {
    const p = info(i);
    return JSON.stringify([identity(i), p.legacy, p.valid, p.revision, p.episode, p.mode, p.unknownIds]);
  }
  function resumeFields(snapshot, current, acknowledged = false) {
    const p = info(snapshot), now = info(current);
    if (!current || identity(snapshot) !== identity(current) || signature(snapshot) !== signature(current)) throw new Error('Pause state changed. Close, refresh and confirm again.');
    if (!p.valid || !now.valid) throw new Error('Resume information is incomplete. Refresh server status.');
    if (p.legacy) return {};
    if (current.can_resume !== true || !['stopped', 'paused'].includes(current.state) || p.mode !== 'pause' || !p.episode || p.revision < 1 || p.hardBlockers.length || now.hardBlockers.length) throw new Error('Server has not confirmed a safe pause. Refresh shortly.');
    if (p.unknownIds.length && !acknowledged) throw new Error('Acknowledge possible repeated requests and charges first.');
    return { expected_pause_revision: p.revision, expected_pause_episode_id: p.episode,
      ack_unknown_request_ids: p.unknownIds.slice() };
  }
  return { info, describe, signature, resumeFields };
});
