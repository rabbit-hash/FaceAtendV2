import { useCallback, useEffect, useRef, useState } from 'react';
import Webcam from 'react-webcam';
import Sidebar from '../../components/Sidebar';
import api from '../../utils/api';
import AnimatedSection from '../../components/AnimatedSection';
import GlassCard from '../../components/GlassCard';
import {
  Camera,
  Power,
  X,
  PlusCircle,
  UserCheck,
  Edit3,
  Trash2,
  Hand,
  ThumbsUp,
  Smile,
  ShieldCheck,
  ShieldAlert,
  Sun,
  Cpu,
  Download,
  FlaskConical,
  AlertTriangle,
} from 'lucide-react';
import { clsx } from 'clsx';
import {
  CONSECUTIVE_FRAMES_REQUIRED,
  COOLDOWN_MS,
  captureSharpestOfThree,
  getMediaPipeFaceMesh,
  getMediaPipeHands,
  isHighFivePose,
  isSmilePose,
  isThumbsUpPose,
} from '../../utils/gestureTriggers';

const TRIGGER_OPTIONS = [
  { value: 'high_five', label: 'High-Five (V2)', icon: Hand, hint: 'Angkat telapak tangan terbuka (5 jari)' },
  { value: 'thumbs_up', label: 'Thumbs-Up (Uji E1)', icon: ThumbsUp, hint: 'Acungkan jempol ke kamera' },
  { value: 'smile', label: 'Smile (V1)', icon: Smile, hint: 'Senyum ke arah kamera' },
  { value: 'manual', label: 'Manual', icon: Camera, hint: 'Klik tombol Capture Manual' },
];

export default function DosenAttendance() {
  const webcamRef = useRef(null);
  const rafRef = useRef(null);
  const cooldownRef = useRef(false);
  const processingRef = useRef(false);
  const startTimeoutRef = useRef(null);
  const frameStreakRef = useRef(0);
  const gestureStartTsRef = useRef(null);
  const cueStartTsRef = useRef(null);
  const ftrCooldownRef = useRef(false);
  const ftrHitsRef = useRef(0);
  const activeLoopStopRef = useRef(null);

  const [schedules, setSchedules] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [selectedSchedule, setSelectedSchedule] = useState('');
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [log, setLog] = useState([]);
  const [liveStatus, setLiveStatus] = useState('');
  const [gestureStreak, setGestureStreak] = useState(0);
  const [gestureActive, setGestureActive] = useState(false);
  const [loading, setLoading] = useState(true);
  const [processing, setProcessing] = useState(false);

  // V2 CV configuration state (automatic all-3-model ensemble by default)
  const [triggerMode, setTriggerMode] = useState('high_five');
  const [lowLightMode, setLowLightMode] = useState('auto'); // auto | on | off
  const [livenessEnabled, setLivenessEnabled] = useState(true);
  const [lastCaptureResult, setLastCaptureResult] = useState(null);
  const [overlayBoxData, setOverlayBoxData] = useState(null);
  const overlayTimerRef = useRef(null);
  const [lastTriggerMs, setLastTriggerMs] = useState(null);

  // Experiment mode (E1, E2, E3 logging matching Workplan Fase 1)
  const [experimentMode, setExperimentMode] = useState(false);
  const [experimentType, setExperimentType] = useState('E2_recognition');
  const [groupId, setGroupId] = useState('G01');
  const [participantId, setParticipantId] = useState('P01');
  const [trialNo, setTrialNo] = useState(1);
  const [attackType, setAttackType] = useState('bona_fide');
  const [lightingCondition, setLightingCondition] = useState('normal');
  const [luxValue, setLuxValue] = useState('');
  const [groundTruthLabel, setGroundTruthLabel] = useState('');
  const [expCount, setExpCount] = useState(0);
  const [cueTimerActive, setCueTimerActive] = useState(false);
  const [ftrMonitorActive, setFtrMonitorActive] = useState(false);
  const [ftrHits, setFtrHits] = useState(0);
  const [recordedConditions, setRecordedConditions] = useState([]);
  const [autoSavedJsonInfo, setAutoSavedJsonInfo] = useState(null);

  // Keep refs synced with state for RAF callbacks
  const configRef = useRef({});
  configRef.current = {
    triggerMode,
    lowLightMode,
    livenessEnabled,
    experimentMode,
    experimentType,
    groupId,
    participantId,
    trialNo,
    attackType,
    lightingCondition,
    luxValue,
    groundTruthLabel,
    cueTimerActive,
    ftrMonitorActive,
  };

  // Override modal
  const [showOverrideModal, setShowOverrideModal] = useState(false);
  const [editingSchedule, setEditingSchedule] = useState(null);
  const [editingOverrideId, setEditingOverrideId] = useState(null);
  const [overrideForm, setOverrideForm] = useState({
    original_date: '',
    replacement_date: '',
    new_start_time: '',
    new_end_time: '',
    new_room: '',
    reason: '',
  });

  // ── Data fetching ─────────────────────────────────────────
  const refreshData = useCallback(async () => {
    try {
      const [schRes, sesRes] = await Promise.all([
        api.get('/api/schedules/my'),
        api.get('/api/attendance/sessions'),
      ]);
      setSchedules(schRes.data || []);
      setSessions(sesRes.data || []);
      const open = (sesRes.data || []).find((s) => s.status === 'open');
      if (open) setActiveSessionId(open.id);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshData();
  }, [refreshData]);

  // ── Add entries to live log (supports multi-face group capture!) ──
  const addLogEntries = useCallback(
    (entries) => {
      if (!entries || entries.length === 0) return;
      const nowStr = new Date().toLocaleTimeString('id-ID', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
      setLog((prev) => {
        const next = [...prev];
        for (const entry of entries) {
          const key = `${entry.nim}_${activeSessionId}`;
          if (!next.find((p) => p._key === key)) {
            next.unshift({ ...entry, _key: key, time: nowStr });
          }
        }
        return next;
      });
    },
    [activeSessionId]
  );

  // ── Helper: idle prompt text per trigger ──────────────────
  const getIdleStatusText = useCallback((mode) => {
    const found = TRIGGER_OPTIONS.find((t) => t.value === mode);
    if (!found) return 'Siap menerima absensi...';
    if (mode === 'high_five') return '✋ Angkat tangan (High-Five) untuk absen...';
    if (mode === 'thumbs_up') return '👍 Acungkan jempol (Thumbs-Up) untuk absen...';
    if (mode === 'smile') return '😊 Senyum ke kamera untuk absen...';
    return '📷 Mode Manual — klik Capture Sekarang';
  }, []);

  // ── Sharpest-of-3 Capture & V2 Recognize ──────────────────
  const captureAndRecognize = useCallback(
    async (sessionId, triggerResponseMs = null, overrideTriggerType = null) => {
      const videoEl = webcamRef.current?.video;
      if (!videoEl || cooldownRef.current) {
        processingRef.current = false;
        return;
      }

      cooldownRef.current = true;
      setProcessing(true);
      setLiveStatus('📸 Memilih frame tertajam (3 frame)...');

      const cfg = configRef.current;

      try {
        const captured = await captureSharpestOfThree(videoEl);
        if (!captured?.dataUrl) {
          setLiveStatus('❌ Gagal mengambil gambar dari kamera');
          return;
        }

        setLiveStatus(
          `🔍 Memproses Ensemble 3 Model${cfg.livenessEnabled ? ' + Anti-Spoof' : ''}...`
        );

        const payload = {
          image: captured.dataUrl,
          session_id: sessionId,
          model_name: 'auto',
          liveness_enabled: cfg.livenessEnabled,
          low_light_mode: cfg.lowLightMode,
          trigger_type: overrideTriggerType || cfg.triggerMode,
          trigger_response_ms: triggerResponseMs,
        };

        if (cfg.experimentMode) {
          payload.log_experiment = true;
          payload.experiment_type = cfg.experimentType;
          payload.group_id = cfg.groupId;
          payload.participant_id = cfg.participantId;
          payload.trial_no = Number(cfg.trialNo) || 1;
          payload.attack_type = cfg.attackType;
          payload.lighting_condition = cfg.lightingCondition;
          if (cfg.luxValue !== '') payload.lux_value = Number(cfg.luxValue);
          if (cfg.groundTruthLabel.trim()) {
            payload.ground_truth_label = cfg.groundTruthLabel.trim();
          } else if (cfg.experimentType === 'E3_antispoof') {
            payload.ground_truth_label = cfg.attackType;
          }
        }

        const res = await api.post('/api/face/recognize', payload);
        const d = res.data;
        setLastCaptureResult({
          ...d,
          clientSharpness: captured.sharpnessScore,
          frameScores: captured.frameScores,
        });
        if (d.faces && d.faces.length > 0 && d.frame_size?.length === 2) {
          setOverlayBoxData({ faces: d.faces, frameSize: d.frame_size });
          if (overlayTimerRef.current) clearTimeout(overlayTimerRef.current);
          overlayTimerRef.current = setTimeout(() => setOverlayBoxData(null), 4000);
        }
        if (cfg.experimentMode) {
          setExpCount((c) => c + 1);
        }

        if (d.recorded && d.recorded.length > 0) {
          setLiveStatus(`✓ ${d.message}`);
          addLogEntries(d.recorded);
        } else if (d.spoof_detected && !d.recognized) {
          setLiveStatus(`🛑 ${d.message}`);
        } else if (d.already_absent) {
          setLiveStatus(`⚠ ${d.message}`);
        } else if (!d.recognized) {
          setLiveStatus(`❌ ${d.message || 'Wajah tidak dikenali'}`);
        } else {
          setLiveStatus(`✓ ${d.message}`);
        }
      } catch (err) {
        const msg = err?.response?.data?.detail || 'Gagal menghubungi server';
        setLiveStatus(`❌ Error: ${msg}`);
      } finally {
        processingRef.current = false;
        setProcessing(false);
        frameStreakRef.current = 0;
        gestureStartTsRef.current = null;
        setGestureStreak(0);
        setGestureActive(false);

        setTimeout(() => {
          cooldownRef.current = false;
          setLiveStatus(getIdleStatusText(configRef.current.triggerMode));
        }, COOLDOWN_MS);
      }
    },
    [addLogEntries, getIdleStatusText]
  );

  // ── Log Lux Meter Reading (lux_log.csv) ───────────────────
  const handleLogLux = async () => {
    const cfg = configRef.current;
    if (cfg.luxValue === '') {
      alert('Isi angka Lux Meter terlebih dahulu');
      return;
    }
    try {
      await api.post('/api/experiments/log', {
        experiment_type: 'lux_log',
        session_id: activeSessionId,
        group_id: cfg.groupId,
        lighting_condition: cfg.lightingCondition,
        lux_value: Number(cfg.luxValue),
      });
      setExpCount((c) => c + 1);
      setLiveStatus(`💡 Lux dicatat: ${cfg.luxValue} lux (${cfg.lightingCondition}, ${cfg.groupId})`);
    } catch (err) {
      alert(err?.response?.data?.detail || 'Gagal mencatat lux meter');
    }
  };

  // ── E1 Start Cue Timer (R_time from operator "Mulai!" cue) ─
  const handleStartCueTimer = () => {
    cueStartTsRef.current = performance.now();
    setCueTimerActive(true);
    setLiveStatus(`⏱ Trial #${trialNo} dimulai — minta peserta lakukan ${activeTriggerMeta.label}!`);
  };

  // ── E1 Automatic Non-Trigger FTR Counter Mode ─────────────
  const handleToggleFtrMonitor = async () => {
    const cfg = configRef.current;
    if (!ftrMonitorActive) {
      ftrHitsRef.current = 0;
      setFtrHits(0);
      setFtrMonitorActive(true);
      setLiveStatus('🔴 Uji Non-Trigger FTR aktif (ngobrol/tertawa/melambai) — salah picu dihitung otomatis...');
      return;
    }

    // Stop FTR monitor: if 0 false triggers occurred during the trial, record a clean non-trigger pass
    setFtrMonitorActive(false);
    if (ftrHitsRef.current === 0) {
      try {
        await api.post('/api/experiments/log', {
          experiment_type: 'E1_trigger',
          session_id: activeSessionId,
          group_id: cfg.groupId,
          participant_id: cfg.participantId,
          trial_no: Number(cfg.trialNo) || 1,
          attack_type: 'non_trigger',
          is_non_trigger: true,
          trigger_type: cfg.triggerMode,
          lighting_condition: cfg.lightingCondition,
          lux_value: cfg.luxValue !== '' ? Number(cfg.luxValue) : null,
          is_false_trigger: false,
        });
        setExpCount((c) => c + 1);
        setLiveStatus('✓ Non-Trigger Trial selesai: 0 False Trigger tercatat!');
      } catch (err) {
        alert(err?.response?.data?.detail || 'Gagal mencatat non-trigger trial');
      }
    } else {
      setLiveStatus(`⚠ Non-Trigger Trial selesai: ${ftrHitsRef.current} False Trigger tercatat otomatis.`);
    }
  };

  // ── Load recorded conditions summary for post-session export ─
  const fetchRecordedConditions = useCallback(async () => {
    try {
      const res = await api.get('/api/experiments/conditions');
      setRecordedConditions(res.data?.conditions || []);
      if (typeof res.data?.total_logs === 'number') {
        setExpCount(res.data.total_logs);
      }
    } catch {
      // Ignore if endpoint unavailable
    }
  }, []);

  useEffect(() => {
    if (experimentMode && !activeSessionId) {
      fetchRecordedConditions();
    }
  }, [experimentMode, activeSessionId, fetchRecordedConditions]);

  // ── Export Workplan CSV/JSON files ────────────────────────
  const handleExportFile = async (endpoint, filename, params = {}) => {
    try {
      const res = await api.get(endpoint, { params, responseType: 'blob' });
      const url = window.URL.createObjectURL(new Blob([res.data]));
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', filename);
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
      setLiveStatus(`✓ File diekspor: ${filename}`);
    } catch (err) {
      alert(`Gagal mengunduh ${filename}`);
    }
  };

  const handleExportCondition = (cond) => {
    const params = {};
    if (cond.group_id) params.group_id = cond.group_id;
    if (cond.lighting_condition) params.lighting_condition = cond.lighting_condition;

    let endpoint = '/api/experiments/export.csv';
    const parts = [];
    if (cond.experiment_type === 'E1_trigger') {
      endpoint = '/api/experiments/export/e1_triggers.csv';
      parts.push('e1');
      if (cond.group_id) parts.push(cond.group_id);
      if (cond.trigger_type) {
        params.trigger_type = cond.trigger_type;
        parts.push(cond.trigger_type);
      }
      if (cond.lighting_condition) parts.push(cond.lighting_condition);
    } else if (cond.experiment_type === 'E2_recognition') {
      endpoint = '/api/experiments/export/e2_recognition.csv';
      parts.push('e2');
      if (cond.group_id) parts.push(cond.group_id);
      if (cond.lighting_condition) parts.push(cond.lighting_condition);
      if (cond.zero_dce_enabled !== null && cond.zero_dce_enabled !== undefined) {
        params.zero_dce_enabled = cond.zero_dce_enabled;
        parts.push(cond.zero_dce_enabled ? 'dce_on' : 'dce_off');
      }
    } else if (cond.experiment_type === 'E3_antispoof') {
      endpoint = '/api/experiments/export/e3_antispoofing.csv';
      parts.push('e3');
      if (cond.group_id) parts.push(cond.group_id);
      if (cond.attack_type) {
        params.attack_type = cond.attack_type;
        parts.push(cond.attack_type);
      }
      if (cond.lighting_condition) parts.push(cond.lighting_condition);
    } else if (cond.experiment_type === 'lux_log') {
      endpoint = '/api/experiments/export/lux_log.csv';
      parts.push('lux');
      if (cond.group_id) parts.push(cond.group_id);
      if (cond.lighting_condition) parts.push(cond.lighting_condition);
    }

    const filename = `${parts.join('_') || 'experiment'}.csv`;
    handleExportFile(endpoint, filename, params);
  };

  // ── Gesture / Expression Detection Loop ───────────────────
  const startDetectionLoop = useCallback(
    (sessionId, mode) => {
      if (activeLoopStopRef.current) {
        activeLoopStopRef.current();
        activeLoopStopRef.current = null;
      }

      frameStreakRef.current = 0;
      gestureStartTsRef.current = null;
      setGestureStreak(0);
      setGestureActive(false);

      if (mode === 'manual') {
        setLiveStatus(getIdleStatusText('manual'));
        return;
      }

      let active = true;
      let detector = null;

      const handlePoseMatch = (matched) => {
        if (!active || cooldownRef.current || processingRef.current) return;
        if (matched) {
          if (frameStreakRef.current === 0) {
            gestureStartTsRef.current = performance.now();
          }
          frameStreakRef.current += 1;
          setGestureStreak(Math.min(frameStreakRef.current, CONSECUTIVE_FRAMES_REQUIRED));
          setGestureActive(true);

          if (frameStreakRef.current >= CONSECUTIVE_FRAMES_REQUIRED) {
            const cfg = configRef.current;
            const nowTs = performance.now();

            // Automatic FTR Non-Trigger Counter Mode: count false activation without capturing attendance
            if (cfg.experimentMode && cfg.ftrMonitorActive) {
              if (!ftrCooldownRef.current) {
                ftrCooldownRef.current = true;
                ftrHitsRef.current += 1;
                setFtrHits(ftrHitsRef.current);
                const rtMs = gestureStartTsRef.current
                  ? Number((nowTs - gestureStartTsRef.current).toFixed(2))
                  : null;
                api
                  .post('/api/experiments/log', {
                    experiment_type: 'E1_trigger',
                    session_id: sessionId,
                    group_id: cfg.groupId,
                    participant_id: cfg.participantId,
                    trial_no: Number(cfg.trialNo) || 1,
                    attack_type: 'non_trigger',
                    is_non_trigger: true,
                    trigger_type: mode,
                    lighting_condition: cfg.lightingCondition,
                    lux_value: cfg.luxValue !== '' ? Number(cfg.luxValue) : null,
                    trigger_response_ms: rtMs,
                    is_false_trigger: true,
                  })
                  .then(() => setExpCount((c) => c + 1))
                  .catch(console.error);
                setLiveStatus(`⚠ False Trigger #${ftrHitsRef.current} tercatat otomatis (${mode})`);
                setTimeout(() => {
                  ftrCooldownRef.current = false;
                }, COOLDOWN_MS);
              }
              frameStreakRef.current = 0;
              gestureStartTsRef.current = null;
              setGestureStreak(0);
              setGestureActive(false);
              return;
            }

            // Compute R_time: prefer full operator cue timer if started, otherwise gesture hold duration
            const baseTs = cueStartTsRef.current || gestureStartTsRef.current;
            const responseMs = baseTs ? Number((nowTs - baseTs).toFixed(2)) : null;
            if (cueStartTsRef.current) {
              cueStartTsRef.current = null;
              setCueTimerActive(false);
            }
            setLastTriggerMs(responseMs);
            processingRef.current = true;
            captureAndRecognize(sessionId, responseMs, mode);
          }
        } else {
          frameStreakRef.current = 0;
          gestureStartTsRef.current = null;
          setGestureStreak(0);
          setGestureActive(false);
        }
      };

      const init = async () => {
        try {
          if (mode === 'high_five' || mode === 'thumbs_up') {
            setLiveStatus('⏳ Memuat MediaPipe Hands (21 landmarks)...');
            detector = await getMediaPipeHands();
            detector.onResults((results) => {
              if (!active) return;
              const hands = results.multiHandLandmarks || [];
              const handedness = results.multiHandedness || [];
              let matched = false;
              for (let i = 0; i < hands.length; i++) {
                const conf = handedness[i]?.score ?? 1.0;
                if (mode === 'high_five' && isHighFivePose(hands[i], conf)) {
                  matched = true;
                  break;
                }
                if (mode === 'thumbs_up' && isThumbsUpPose(hands[i], conf)) {
                  matched = true;
                  break;
                }
              }
              handlePoseMatch(matched);
            });
          } else {
            setLiveStatus('⏳ Memuat MediaPipe FaceMesh...');
            detector = await getMediaPipeFaceMesh();
            detector.onResults((results) => {
              if (!active) return;
              const matched = isSmilePose(results.multiFaceLandmarks);
              handlePoseMatch(matched);
            });
          }
          if (active) setLiveStatus(getIdleStatusText(mode));
        } catch (err) {
          console.error('MediaPipe load error:', err);
          if (active) {
            setLiveStatus('❌ Gagal memuat MediaPipe dari CDN. Gunakan tombol Capture Manual.');
          }
          return;
        }

        const sendFrame = async () => {
          if (!active) return;
          if (webcamRef.current?.video?.readyState === 4 && detector) {
            try {
              await detector.send({ image: webcamRef.current.video });
            } catch {
              // Ignore transient frame errors
            }
          }
          if (active) rafRef.current = requestAnimationFrame(sendFrame);
        };
        sendFrame();
      };

      init().catch(console.error);

      activeLoopStopRef.current = () => {
        active = false;
        if (rafRef.current) cancelAnimationFrame(rafRef.current);
      };
    },
    [captureAndRecognize, getIdleStatusText]
  );

  // ── Camera controls ───────────────────────────────────────
  const stopCamera = useCallback(() => {
    setIsCameraActive(false);
    setGestureActive(false);
    setGestureStreak(0);
    setLiveStatus('');
    setOverlayBoxData(null);
    if (overlayTimerRef.current) {
      clearTimeout(overlayTimerRef.current);
      overlayTimerRef.current = null;
    }
    if (activeLoopStopRef.current) {
      activeLoopStopRef.current();
      activeLoopStopRef.current = null;
    }
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    if (startTimeoutRef.current) {
      clearTimeout(startTimeoutRef.current);
      startTimeoutRef.current = null;
    }
  }, []);

  const startCamera = useCallback(() => {
    stopCamera();
    setIsCameraActive(true);
    setLiveStatus(getIdleStatusText(configRef.current.triggerMode));
  }, [stopCamera, getIdleStatusText]);

  // Single unified effect to start/restart gesture detector without double-init race
  useEffect(() => {
    if (!isCameraActive || !activeSessionId) return;
    if (startTimeoutRef.current) clearTimeout(startTimeoutRef.current);
    startTimeoutRef.current = setTimeout(() => {
      startDetectionLoop(activeSessionId, triggerMode);
    }, 800);
    return () => {
      if (startTimeoutRef.current) {
        clearTimeout(startTimeoutRef.current);
        startTimeoutRef.current = null;
      }
      if (activeLoopStopRef.current) {
        activeLoopStopRef.current();
        activeLoopStopRef.current = null;
      }
    };
  }, [triggerMode, isCameraActive, activeSessionId, startDetectionLoop]);

  useEffect(() => () => stopCamera(), [stopCamera]);

  // ── Session controls ──────────────────────────────────────
  const handleOpenSession = async () => {
    if (!selectedSchedule) return;
    try {
      const r = await api.post('/api/attendance/sessions/open', {
        schedule_id: Number(selectedSchedule),
      });
      const sessionId = r.data?.session_id;
      if (sessionId) {
        setActiveSessionId(sessionId);
        setLog([]);
        setLastCaptureResult(null);
        await refreshData();
        startCamera(sessionId);
      }
    } catch (err) {
      alert(err?.response?.data?.detail || 'Gagal membuka sesi');
    }
  };

  const handleCloseSession = async () => {
    if (!activeSessionId) return;
    try {
      await api.post(`/api/attendance/sessions/${activeSessionId}/close`);
      stopCamera();
      setActiveSessionId(null);
      await refreshData();
      // Auto-save master JSON backup & refresh recorded conditions for manual CSV export
      try {
        const saved = await api.post('/api/experiments/autosave-json');
        if (saved.data?.total > 0) {
          setAutoSavedJsonInfo({
            filename: saved.data.filename,
            total: saved.data.total,
          });
        }
        await fetchRecordedConditions();
      } catch {
        // Non-blocking if autosave fails
      }
    } catch (err) {
      alert(err?.response?.data?.detail || 'Gagal menutup sesi');
    }
  };

  // ── Override modal helpers ────────────────────────────────
  const openOverrideModal = (schedule, override = null) => {
    setEditingSchedule(schedule);
    setEditingOverrideId(override?.id || null);
    setOverrideForm({
      original_date: override?.original_date || schedule.upcoming_regular_date || '',
      replacement_date: override?.replacement_date || '',
      new_start_time: override?.new_start_time || schedule.start_time,
      new_end_time: override?.new_end_time || schedule.end_time,
      new_room: override?.new_room || schedule.room,
      reason: override?.reason || '',
    });
    setShowOverrideModal(true);
  };

  const handleSaveOverride = async (e) => {
    e.preventDefault();
    if (!editingSchedule) return;
    try {
      if (editingOverrideId) {
        await api.put(`/api/schedules/overrides/${editingOverrideId}`, overrideForm);
      } else {
        await api.post(`/api/schedules/${editingSchedule.id}/overrides`, overrideForm);
      }
      setShowOverrideModal(false);
      setEditingSchedule(null);
      setEditingOverrideId(null);
      await refreshData();
    } catch (err) {
      alert(err?.response?.data?.detail || 'Gagal menyimpan kelas pengganti');
    }
  };

  const handleDeleteOverride = async (overrideId) => {
    if (!confirm('Hapus jadwal pengganti ini?')) return;
    try {
      await api.delete(`/api/schedules/overrides/${overrideId}`);
      await refreshData();
    } catch (err) {
      alert(err?.response?.data?.detail || 'Gagal menghapus');
    }
  };

  const statusColor = liveStatus.startsWith('✓')
    ? 'rgba(16,185,129,0.92)'
    : liveStatus.startsWith('🛑')
      ? 'rgba(220,38,38,0.92)'
      : liveStatus.startsWith('⚠') || liveStatus.startsWith('❌')
        ? 'rgba(245,158,11,0.92)'
        : gestureActive
          ? 'rgba(99,102,241,0.92)'
          : 'rgba(0,0,0,0.75)';

  const activeTriggerMeta =
    TRIGGER_OPTIONS.find((t) => t.value === triggerMode) || TRIGGER_OPTIONS[0];
  const TriggerIcon = activeTriggerMeta.icon;

  return (
    <div className="layout">
      <Sidebar />
      <div className="main-content">
        {/* Header */}
        <AnimatedSection delay={0.08}>
          <div className="mb-6 flex flex-col sm:flex-row sm:items-end justify-between gap-3">
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="page-title">Sesi Absensi Kelas</h1>
                <span className="badge bg-[var(--accent-bg)] text-[var(--accent)] text-[11px]">
                  FaceAttend V2
                </span>
              </div>
              <p className="page-sub">
                Multi-face group capture dengan High-Five trigger, Zero-DCE++ low-light, dan MobileNetV3 Anti-Spoofing
              </p>
            </div>
            <button
              className={clsx(
                'btn btn-sm border',
                experimentMode
                  ? 'btn-accent border-transparent'
                  : 'btn-ghost border-[var(--border)]'
              )}
              onClick={() => setExperimentMode((v) => !v)}
            >
              <FlaskConical size={15} />
              {experimentMode ? `Mode Eksperimen Aktif (${expCount})` : 'Mode Eksperimen (E1–E3)'}
            </button>
          </div>
        </AnimatedSection>

        {/* Session & V2 CV Configuration */}
        <AnimatedSection delay={0.14}>
          <GlassCard className="mb-5 p-5 space-y-4">
            <div className="flex flex-col md:flex-row gap-4 items-end justify-between">
              <div className="w-full md:w-[58%]">
                <label className="input-label">Pilih Jadwal Kelas</label>
                <select
                  className="select-field"
                  value={selectedSchedule}
                  onChange={(e) => setSelectedSchedule(e.target.value)}
                  disabled={activeSessionId !== null}
                >
                  <option value="">-- Silakan Pilih Jadwal --</option>
                  {schedules.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex flex-wrap gap-2.5 w-full md:w-auto">
                {!activeSessionId ? (
                  <button
                    className="btn btn-accent w-full md:w-auto"
                    disabled={!selectedSchedule}
                    onClick={handleOpenSession}
                  >
                    <Power size={16} /> Buka Sesi Absensi
                  </button>
                ) : (
                  <>
                    <button
                      className={clsx('btn', isCameraActive ? 'btn-ghost' : 'btn-primary')}
                      onClick={() =>
                        isCameraActive ? stopCamera() : startCamera(activeSessionId)
                      }
                    >
                      <Camera size={16} />
                      {isCameraActive ? 'Jeda Kamera' : 'Mulai Kamera'}
                    </button>
                    {isCameraActive && (
                      <button
                        className="btn btn-accent"
                        disabled={processing}
                        onClick={() => {
                          if (!processingRef.current && !cooldownRef.current) {
                            processingRef.current = true;
                            captureAndRecognize(activeSessionId, 0, 'manual');
                          }
                        }}
                      >
                        <Camera size={16} /> Capture Manual
                      </button>
                    )}
                    <button className="btn btn-danger-soft" onClick={handleCloseSession}>
                      <X size={16} /> Akhiri Sesi
                    </button>
                  </>
                )}
              </div>
            </div>

            {/* Automatic V2 Pipeline Status Strip (no manual model selection needed) */}
            <div className="flex flex-wrap items-center gap-2 pt-3 border-t border-[var(--border)] text-[11px] font-semibold">
              <span className="px-2.5 py-1 rounded-lg bg-[var(--surface2)] border border-[var(--border)] text-[var(--text-2)] flex items-center gap-1.5">
                <TriggerIcon size={13} className="text-indigo-400" />
                Trigger: <b className="text-[var(--text-1)]">{activeTriggerMeta.label}</b>
              </span>
              <span className="px-2.5 py-1 rounded-lg bg-[var(--surface2)] border border-[var(--border)] text-[var(--text-2)] flex items-center gap-1.5">
                <Cpu size={13} className="text-emerald-400" />
                AI Otomatis: <b className="text-[var(--text-1)]">Ensemble 3 Model (Buffalo_S + EdgeFace-XS + GhostFaceNetV2)</b>
              </span>
              <span className="px-2.5 py-1 rounded-lg bg-[var(--surface2)] border border-[var(--border)] text-[var(--text-2)] flex items-center gap-1.5">
                <Sun size={13} className="text-amber-400" />
                Zero-DCE++: <b className="text-[var(--text-1)] uppercase">{lowLightMode}</b>
              </span>
              <span
                className={clsx(
                  'px-2.5 py-1 rounded-lg border flex items-center gap-1.5',
                  livenessEnabled
                    ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                    : 'bg-[var(--surface2)] border-[var(--border)] text-[var(--text-3)]'
                )}
              >
                {livenessEnabled ? <ShieldCheck size={13} /> : <ShieldAlert size={13} />}
                Anti-Spoofing: <b>{livenessEnabled ? 'MobileNetV3 Aktif' : 'Nonaktif'}</b>
              </span>
            </div>

            {/* Collapsible Experiment Telemetry Controls (Workplan Fase 1: E1, E2, E3 + Lux) */}
            {experimentMode && (
              <div className="p-4 rounded-xl bg-[var(--surface2)] border border-[var(--accent)]/30 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-[var(--accent)] flex items-center gap-1.5">
                    <FlaskConical size={14} /> Panel Eksperimen Workplan (E1 / E2 / E3 • {expCount} log)
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      className={clsx(
                        'btn btn-sm text-xs',
                        cueTimerActive
                          ? 'bg-indigo-600 text-white border-transparent animate-pulse'
                          : 'btn-ghost border-[var(--border)]'
                      )}
                      onClick={handleStartCueTimer}
                    >
                      {cueTimerActive ? '⏱ Menunggu Gestur...' : '▶ Mulai Cue Timer E1'}
                    </button>
                    <button
                      type="button"
                      className={clsx(
                        'btn btn-sm text-xs',
                        ftrMonitorActive
                          ? 'bg-red-600 text-white border-transparent'
                          : 'btn-ghost border-[var(--border)]'
                      )}
                      onClick={handleToggleFtrMonitor}
                    >
                      <AlertTriangle size={13} />
                      {ftrMonitorActive
                        ? `⏹ Stop FTR (${ftrHits} False)`
                        : '🔴 Uji Non-Trigger FTR'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm border-[var(--border)] text-xs"
                      onClick={handleLogLux}
                    >
                      💡 Catat Lux
                    </button>
                  </div>
                </div>

                {/* Row 1: Experiment IDs (Within-Subject G01-G06, P01-P30, Trial #, Attack Type) */}
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                  <div>
                    <label className="input-label text-[11px]">Eksperimen</label>
                    <select
                      className="select-field text-xs py-1.5"
                      value={experimentType}
                      onChange={(e) => setExperimentType(e.target.value)}
                    >
                      <option value="E1_trigger">E1 — Trigger</option>
                      <option value="E2_recognition">E2 — FR &amp; Low-Light</option>
                      <option value="E3_antispoof">E3 — Anti-Spoofing</option>
                    </select>
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Group ID</label>
                    <select
                      className="select-field text-xs py-1.5"
                      value={groupId}
                      onChange={(e) => setGroupId(e.target.value)}
                    >
                      {['G01', 'G02', 'G03', 'G04', 'G05', 'G06'].map((g) => (
                        <option key={g} value={g}>{g}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Participant ID</label>
                    <input
                      type="text"
                      className="input text-xs py-1.5 bg-[var(--bg)]"
                      placeholder="P01..P30 / G01_ALL"
                      value={participantId}
                      onChange={(e) => setParticipantId(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Trial # (Manual)</label>
                    <input
                      type="number"
                      min={1}
                      className="input text-xs py-1.5 bg-[var(--bg)]"
                      value={trialNo}
                      onChange={(e) => {
                        const raw = e.target.value;
                        setTrialNo(raw === '' ? '' : Math.max(1, Number(raw) || 1));
                      }}
                    />
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Attack / Tipe (E3)</label>
                    <select
                      className="select-field text-xs py-1.5"
                      value={attackType}
                      onChange={(e) => setAttackType(e.target.value)}
                    >
                      <option value="bona_fide">Bona Fide (Asli)</option>
                      <option value="print">Print A4 (Spoof)</option>
                      <option value="replay">Screen Replay (Spoof)</option>
                    </select>
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Ground Truth</label>
                    <input
                      type="text"
                      className="input text-xs py-1.5 bg-[var(--bg)]"
                      placeholder="Nama / bona_fide"
                      value={groundTruthLabel}
                      onChange={(e) => setGroundTruthLabel(e.target.value)}
                    />
                  </div>
                </div>

                {/* Row 2: Trigger, Zero-DCE++, Anti-Spoof, Lighting & Lux */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  <div>
                    <label className="input-label text-[11px]">Trigger Uji (E1)</label>
                    <select
                      className="select-field text-xs py-1.5"
                      value={triggerMode}
                      onChange={(e) => setTriggerMode(e.target.value)}
                    >
                      {TRIGGER_OPTIONS.map((t) => (
                        <option key={t.value} value={t.value}>
                          {t.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Zero-DCE++ (RQ3)</label>
                    <select
                      className="select-field text-xs py-1.5"
                      value={lowLightMode}
                      onChange={(e) => setLowLightMode(e.target.value)}
                    >
                      <option value="auto">Auto</option>
                      <option value="on">Selalu On</option>
                      <option value="off">Off</option>
                    </select>
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Anti-Spoofing</label>
                    <button
                      type="button"
                      onClick={() => setLivenessEnabled((v) => !v)}
                      className={clsx(
                        'w-full py-1.5 px-2.5 rounded-xl text-xs font-bold border transition',
                        livenessEnabled
                          ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-400'
                          : 'bg-[var(--bg)] border-[var(--border)] text-[var(--text-3)]'
                      )}
                    >
                      {livenessEnabled ? 'Aktif' : 'Nonaktif'}
                    </button>
                  </div>
                  <div>
                    <label className="input-label text-[11px]">Cahaya &amp; Lux Meter</label>
                    <div className="flex gap-1.5">
                      <select
                        className="select-field text-xs py-1.5 w-1/2"
                        value={lightingCondition}
                        onChange={(e) => setLightingCondition(e.target.value)}
                      >
                        <option value="normal">Normal (&gt;200)</option>
                        <option value="dim">Dim (&lt;50)</option>
                      </select>
                      <input
                        type="number"
                        className="input text-xs py-1.5 bg-[var(--bg)] w-1/2"
                        placeholder="Lux"
                        value={luxValue}
                        onChange={(e) => setLuxValue(e.target.value)}
                      />
                    </div>
                  </div>
                </div>

                {/* Row 3: During active test hide exports; after Akhiri Sesi show Auto-JSON + Per-Condition Manual CSV Export */}
                {activeSessionId ? (
                  <div className="pt-2 border-t border-[var(--border)] flex items-center justify-between gap-2 text-[11px] text-[var(--text-3)]">
                    <span>
                      ✓ Setiap capture otomatis tersimpan ke database. Klik <b className="text-[var(--text-2)]">Akhiri Sesi</b> setelah selesai uji untuk auto-backup <b className="text-emerald-400">JSON</b> &amp; memunculkan tombol <b className="text-[var(--text-2)]">Export CSV</b> per kondisi.
                    </span>
                  </div>
                ) : (
                  <div className="pt-3 border-t border-[var(--border)] space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[11px] font-bold text-emerald-400 uppercase tracking-wider">
                        Hasil Tes &amp; Export Manual ({expCount} log tersimpan)
                      </span>
                      {autoSavedJsonInfo && (
                        <span className="text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-400 font-semibold">
                          ✓ Auto-saved JSON: exports/{autoSavedJsonInfo.filename} ({autoSavedJsonInfo.total} log)
                        </span>
                      )}
                    </div>

                    {/* Per-Condition Export List */}
                    {recordedConditions.length > 0 ? (
                      <div className="space-y-1.5">
                        <div className="text-[11px] text-[var(--text-3)] font-semibold">
                          Export CSV per Kondisi yang Sudah Diuji:
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                          {recordedConditions.map((c, idx) => {
                            const expShort =
                              c.experiment_type === 'E1_trigger'
                                ? 'E1'
                                : c.experiment_type === 'E2_recognition'
                                ? 'E2'
                                : c.experiment_type === 'E3_antispoof'
                                ? 'E3'
                                : 'LUX';
                            const details = [
                              c.group_id,
                              c.trigger_type,
                              c.attack_type,
                              c.lighting_condition,
                              c.zero_dce_enabled === true
                                ? 'Zero-DCE ON'
                                : c.zero_dce_enabled === false
                                ? 'Zero-DCE OFF'
                                : null,
                            ]
                              .filter(Boolean)
                              .join(' • ');
                            return (
                              <div
                                key={`${c.experiment_type}-${idx}`}
                                className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[var(--bg)] border border-[var(--border)]"
                              >
                                <div className="min-w-0">
                                  <div className="text-xs font-bold text-[var(--text-1)] truncate">
                                    <span className="text-emerald-400 mr-1">{expShort}</span>
                                    {details || 'Umum'}
                                  </div>
                                  <div className="text-[10px] text-[var(--text-3)]">
                                    {c.count} baris tercatat
                                  </div>
                                </div>
                                <button
                                  type="button"
                                  className="btn btn-ghost btn-sm border-[var(--border)] text-[11px] py-1 px-2 shrink-0"
                                  onClick={() => handleExportCondition(c)}
                                >
                                  <Download size={12} /> CSV
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <div className="text-xs text-[var(--text-3)]">
                        Belum ada data eksperimen tercatat. Buka sesi dan jalankan pengujian terlebih dahulu.
                      </div>
                    )}

                    {/* Combined Workplan Exports (for Fase 3 Statistical Analysis) */}
                    <div className="pt-2 border-t border-[var(--border)]/60 flex flex-wrap items-center gap-2">
                      <span className="text-[11px] font-bold text-[var(--text-3)] uppercase tracking-wider mr-1">
                        Export Gabungan:
                      </span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm border-[var(--border)] text-[11px] py-1 px-2.5"
                        onClick={() => handleExportFile('/api/experiments/export/e1_triggers.csv', 'e1_triggers.csv')}
                      >
                        <Download size={12} /> e1_triggers.csv
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm border-[var(--border)] text-[11px] py-1 px-2.5"
                        onClick={() => handleExportFile('/api/experiments/export/e2_recognition.csv', 'e2_recognition.csv')}
                      >
                        <Download size={12} /> e2_recognition.csv
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm border-[var(--border)] text-[11px] py-1 px-2.5"
                        onClick={() => handleExportFile('/api/experiments/export/e3_antispoofing.csv', 'e3_antispoofing.csv')}
                      >
                        <Download size={12} /> e3_antispoofing.csv
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm border-[var(--border)] text-[11px] py-1 px-2.5"
                        onClick={() => handleExportFile('/api/experiments/export/lux_log.csv', 'lux_log.csv')}
                      >
                        <Download size={12} /> lux_log.csv
                      </button>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm text-[11px] py-1 px-2.5"
                        onClick={() => handleExportFile('/api/experiments/export.json', 'faceattend_v2_experiments.json')}
                      >
                        <Download size={12} /> JSON Master
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </GlassCard>
        </AnimatedSection>

        {/* Camera + Live Log */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mb-8">
          {/* Camera */}
          <div className="lg:col-span-8">
            <AnimatedSection delay={0.2}>
              <GlassCard className="p-0 overflow-hidden border-[var(--border)] relative bg-[#050505]">
                {loading ? (
                  <div className="empty-state py-32">Menginisialisasi...</div>
                ) : !activeSessionId ? (
                  <div className="flex flex-col items-center justify-center py-32 px-6 text-center text-[var(--text-3)] bg-[var(--surface)]">
                    <div className="w-16 h-16 rounded-2xl bg-[var(--surface2)] flex items-center justify-center mb-4">
                      <Camera size={32} className="opacity-50" />
                    </div>
                    <p className="font-semibold text-[var(--text-1)] mb-1">Kamera Tidak Aktif</p>
                    <p className="text-sm">Buka sesi absensi terlebih dahulu.</p>
                  </div>
                ) : (
                  <div className="relative w-full aspect-video bg-black flex items-center justify-center">
                    {isCameraActive ? (
                      <>
                        <Webcam
                          ref={webcamRef}
                          screenshotFormat="image/jpeg"
                          screenshotQuality={0.92}
                          className="w-full object-cover aspect-video"
                          videoConstraints={{
                            facingMode: 'user',
                            width: { ideal: 1280 },
                            height: { ideal: 720 },
                            frameRate: { ideal: 30 },
                          }}
                          mirrored
                        />

                        {/* Multi-Face Bounding Box Overlay (mirrored to match webcam preview) */}
                        {overlayBoxData?.faces?.length > 0 && overlayBoxData.frameSize && (
                          <div className="pointer-events-none absolute inset-0 z-10 overflow-hidden">
                            {overlayBoxData.faces.map((f, idx) => {
                              const [fw, fh] = overlayBoxData.frameSize;
                              const [x1, y1, x2, y2] = f.bbox || [0, 0, 0, 0];
                              if (!fw || !fh || x2 <= x1 || y2 <= y1) return null;
                              const leftPct = Math.max(0, ((fw - x2) / fw) * 100);
                              const topPct = Math.max(0, (y1 / fh) * 100);
                              const widthPct = Math.min(100 - leftPct, ((x2 - x1) / fw) * 100);
                              const heightPct = Math.min(100 - topPct, ((y2 - y1) / fh) * 100);
                              const isSpoof = !f.is_live;
                              const isRecognized = f.is_live && f.recognized;
                              const borderCls = isSpoof
                                ? 'border-red-500 bg-red-500/10'
                                : isRecognized
                                  ? 'border-emerald-400 bg-emerald-400/10'
                                  : 'border-amber-400 bg-amber-400/10';
                              const pillCls = isSpoof
                                ? 'bg-red-600 text-white'
                                : isRecognized
                                  ? 'bg-emerald-600 text-white'
                                  : 'bg-amber-500 text-slate-950';
                              const label = isSpoof
                                ? `SPOOF • ${(f.liveness_score * 100).toFixed(0)}%`
                                : isRecognized
                                  ? `✓ ${f.name} • ${(f.score * 100).toFixed(0)}% (LIVE ${(f.liveness_score * 100).toFixed(0)}%)`
                                  : `Unknown • LIVE ${(f.liveness_score * 100).toFixed(0)}%`;

                              return (
                                <div
                                  key={idx}
                                  className={clsx(
                                    'absolute rounded-xl border-2 shadow-lg transition-all duration-200',
                                    borderCls
                                  )}
                                  style={{
                                    left: `${leftPct}%`,
                                    top: `${topPct}%`,
                                    width: `${widthPct}%`,
                                    height: `${heightPct}%`,
                                  }}
                                >
                                  <span
                                    className={clsx(
                                      'absolute -top-6 left-0 px-2 py-0.5 rounded-md text-[11px] font-bold whitespace-nowrap shadow-md',
                                      pillCls
                                    )}
                                  >
                                    {label}
                                  </span>
                                </div>
                              );
                            })}
                          </div>
                        )}

                        {/* HUD top-left */}
                        <div className="absolute top-4 left-4 flex flex-wrap items-center gap-2 z-10">
                          <div className="bg-black/65 backdrop-blur-md rounded-lg px-3 py-1.5 flex items-center gap-2 border border-white/10">
                            <div className="w-2 h-2 rounded-full bg-[var(--green)] animate-ping" />
                            <span className="text-white text-xs font-bold tracking-wider">
                              SESI #{activeSessionId} • 720p
                            </span>
                          </div>
                          <div className="bg-black/65 backdrop-blur-md rounded-lg px-2.5 py-1.5 text-[11px] font-bold text-emerald-300 border border-white/10">
                            Auto 3-Model
                          </div>
                          {livenessEnabled && (
                            <div className="bg-emerald-600/70 backdrop-blur-md rounded-lg px-2.5 py-1.5 text-[11px] font-bold text-white border border-emerald-400/40 flex items-center gap-1">
                              <ShieldCheck size={12} /> FAS
                            </div>
                          )}
                        </div>

                        {/* Gesture indicator top-right */}
                        <div
                          className={clsx(
                            'absolute top-4 right-4 px-3 py-1.5 rounded-lg text-xs font-bold border z-10 flex items-center gap-1.5 transition-all duration-150',
                            gestureActive
                              ? 'bg-indigo-500/85 border-indigo-300 text-white'
                              : 'bg-black/65 border-white/10 text-white/75'
                          )}
                        >
                          <TriggerIcon size={14} />
                          {triggerMode === 'manual'
                            ? 'Mode Manual'
                            : gestureActive
                              ? `${activeTriggerMeta.label} (${gestureStreak}/${CONSECUTIVE_FRAMES_REQUIRED})`
                              : `Menunggu ${activeTriggerMeta.label}...`}
                        </div>

                        {/* Status bar bottom */}
                        {liveStatus && (
                          <div
                            className="absolute bottom-5 left-1/2 -translate-x-1/2 px-5 py-2.5 rounded-full text-white text-sm font-bold shadow-2xl backdrop-blur-md z-10 flex items-center gap-2 border border-white/20 max-w-[92%] truncate transition-all duration-300"
                            style={{ background: statusColor }}
                          >
                            {liveStatus}
                          </div>
                        )}

                        {/* Processing overlay */}
                        {processing && (
                          <div className="absolute inset-0 bg-black/30 flex items-center justify-center z-20">
                            <div className="bg-black/75 rounded-2xl px-6 py-4 text-white font-bold flex items-center gap-3">
                              <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                              Memproses Pipeline V2...
                            </div>
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="flex flex-col items-center text-[var(--text-3)]">
                        <Camera size={48} className="mb-4 opacity-20" />
                        <p className="text-sm font-medium">
                          Klik &quot;Mulai Kamera&quot; untuk mengaktifkan {activeTriggerMeta.label}.
                        </p>
                      </div>
                    )}
                  </div>
                )}
              </GlassCard>
            </AnimatedSection>

            {/* Instruction & Telemetry Box */}
            {isCameraActive && (
              <AnimatedSection delay={0.25}>
                <div className="mt-3 p-3.5 rounded-xl bg-[var(--surface2)] border border-[var(--border)] text-xs text-[var(--text-2)] space-y-2">
                  <div className="flex items-center gap-2.5">
                    <TriggerIcon size={16} className="text-indigo-400 shrink-0" />
                    <span>
                      <b>{activeTriggerMeta.label}:</b> {activeTriggerMeta.hint} selama{' '}
                      <b>{CONSECUTIVE_FRAMES_REQUIRED} frame berturut-turut</b> (conf ≥ 0.8).
                      Sistem memilih <b>frame tertajam dari 3 frame</b> dan mendukung deteksi{' '}
                      <b>banyak wajah sekaligus (grup)</b>. Cooldown 3 detik.
                    </span>
                  </div>

                  {lastCaptureResult?.telemetry && (
                    <div className="pt-2 border-t border-[var(--border)] flex flex-wrap items-center gap-2 text-[11px] font-mono">
                      <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                        Total: <b>{lastCaptureResult.telemetry.total_backend_ms} ms</b>
                      </span>
                      <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                        Zero-DCE++: <b>{lastCaptureResult.telemetry.enhance_ms} ms</b>
                        {lastCaptureResult.low_light?.enhanced ? ' (ON)' : ' (OFF)'}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                        Detect: <b>{lastCaptureResult.telemetry.detect_ms} ms</b>
                      </span>
                      <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                        FAS: <b>{lastCaptureResult.telemetry.liveness_ms} ms</b>
                      </span>
                      {lastCaptureResult.telemetry.per_model_ms ? (
                        Object.entries(lastCaptureResult.telemetry.per_model_ms).map(([m, ms]) => (
                          <span key={m} className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                            {m}: <b>{ms} ms</b>
                          </span>
                        ))
                      ) : (
                        <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                          FR ({lastCaptureResult.model_used}):{' '}
                          <b>{lastCaptureResult.telemetry.recognition_ms} ms</b>
                        </span>
                      )}
                      <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                        Luma: <b>{lastCaptureResult.telemetry.mean_luma}</b>
                      </span>
                      {lastTriggerMs !== null && (
                        <span className="px-2 py-0.5 rounded bg-[var(--bg)] border border-[var(--border)]">
                          Trigger: <b>{lastTriggerMs} ms</b>
                        </span>
                      )}
                    </div>
                  )}

                  {lastCaptureResult?.faces?.length > 0 && (
                    <div className="pt-2 border-t border-[var(--border)] flex flex-wrap gap-2">
                      {lastCaptureResult.faces.map((f, idx) => (
                        <span
                          key={idx}
                          className={clsx(
                            'px-2.5 py-1 rounded-lg text-[11px] font-semibold border',
                            !f.is_live
                              ? 'bg-red-500/15 border-red-500/40 text-red-400'
                              : f.recognized
                                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-400'
                                : 'bg-amber-500/15 border-amber-500/40 text-amber-400'
                          )}
                        >
                          #{idx + 1}{' '}
                          {!f.is_live
                            ? `SPOOF (${f.liveness_score})`
                            : f.recognized
                              ? `${f.name} (sim=${f.score}, live=${f.liveness_score})`
                              : `Unknown (sim=${f.score}, live=${f.liveness_score})`}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </AnimatedSection>
            )}
          </div>

          {/* Live Log */}
          <div className="lg:col-span-4 max-h-[640px] flex flex-col">
            <AnimatedSection delay={0.3} className="h-full">
              <GlassCard className="p-0 h-full flex flex-col">
                <div className="card-header border-b border-[var(--border)] px-5 py-4 flex justify-between items-center bg-[var(--surface2)]">
                  <div className="flex items-center gap-2">
                    <UserCheck size={16} className="text-[var(--accent)]" />
                    <span className="font-bold text-[var(--text-1)] text-sm uppercase tracking-wide">
                      Live Log
                    </span>
                  </div>
                  <span className="badge bg-[var(--accent-bg)] text-[var(--accent)]">
                    {log.length} Terekam
                  </span>
                </div>
                <div className="flex-1 overflow-y-auto custom-scrollbar bg-[var(--surface)] p-2">
                  {log.length === 0 ? (
                    <div className="empty-state h-full flex flex-col justify-center">
                      Belum ada absensi terekam
                    </div>
                  ) : (
                    <div className="flex flex-col gap-2">
                      {log.map((entry, i) => (
                        <div
                          key={i}
                          className="flex items-center gap-3 p-3 rounded-xl bg-[var(--surface2)] border border-[var(--border2)] hover:border-[var(--accent)] transition-colors"
                        >
                          <div className="w-10 h-10 rounded-xl bg-[var(--bg)] border border-[var(--border)] text-[var(--text-1)] flex items-center justify-center font-bold shadow-inner">
                            {entry.name?.charAt(0).toUpperCase()}
                          </div>
                          <div className="min-w-0 flex-1">
                            <p className="text-sm font-bold text-[var(--text-1)] truncate">
                              {entry.name}
                            </p>
                            <p className="text-[11px] font-medium text-[var(--text-3)] uppercase tracking-wider">
                              {entry.nim}
                              {entry.liveness_score !== undefined
                                ? ` • live ${(entry.liveness_score * 100).toFixed(0)}%`
                                : ''}
                            </p>
                          </div>
                          <div className="text-right shrink-0 flex flex-col items-end gap-1">
                            <span
                              className={clsx(
                                'badge py-0.5 px-2 text-[10px]',
                                entry.status === 'hadir' ? 'badge-green' : 'badge-amber'
                              )}
                            >
                              {entry.status === 'hadir' ? 'Hadir' : 'Terlambat'}
                            </span>
                            <span className="text-[10px] font-bold text-[var(--text-3)] font-mono">
                              {entry.time}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </GlassCard>
            </AnimatedSection>
          </div>
        </div>

        {/* Schedule Override Table */}
        <AnimatedSection delay={0.35}>
          <GlassCard className="p-0 border-[var(--blue-bg)] mb-6">
            <div className="card-header border-b border-[var(--border)] px-6 py-4">
              <span className="card-title">Manajemen Jadwal & Kelas Pengganti</span>
            </div>
            {loading ? (
              <div className="empty-state py-12">Memuat jadwal...</div>
            ) : schedules.length === 0 ? (
              <div className="empty-state py-12">Belum ada jadwal dialokasikan ke Anda</div>
            ) : (
              <div className="table-wrap custom-scrollbar rounded-none border-none">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Mata Kuliah</th>
                      <th>Jadwal Utama</th>
                      <th>Status Perubahan</th>
                      <th className="text-right">Aksi</th>
                    </tr>
                  </thead>
                  <tbody>
                    {schedules.map((schedule) => (
                      <tr key={schedule.id}>
                        <td className="align-top">
                          <div className="font-bold text-[var(--text-1)] text-sm">
                            {schedule.course_name}
                          </div>
                          <div className="text-xs text-[var(--text-3)] uppercase font-semibold mt-1">
                            Reguler
                          </div>
                        </td>
                        <td className="align-top">
                          <div className="text-sm font-medium text-[var(--text-2)]">
                            {schedule.day} • {schedule.start_time.slice(0, 5)} -{' '}
                            {schedule.end_time.slice(0, 5)}
                          </div>
                          <div className="text-xs text-[var(--text-3)]">R. {schedule.room}</div>
                        </td>
                        <td className="align-top">
                          {!schedule.overrides?.length ? (
                            <span className="text-[12px] font-medium text-[var(--text-3)]">
                              Tidak ada penggantian
                            </span>
                          ) : (
                            <div className="flex flex-col gap-3">
                              {schedule.overrides.map((ov) => (
                                <div
                                  key={ov.id}
                                  className="bg-[var(--surface2)] border border-[var(--border2)] rounded-xl p-3 relative"
                                >
                                  <div className="absolute top-3 right-3 flex gap-1">
                                    <button
                                      className="p-1.5 text-[var(--text-3)] hover:text-blue-500 rounded bg-[var(--surface)]"
                                      onClick={() => openOverrideModal(schedule, ov)}
                                    >
                                      <Edit3 size={12} />
                                    </button>
                                    <button
                                      className="p-1.5 text-[var(--text-3)] hover:text-red-500 rounded bg-[var(--surface)]"
                                      onClick={() => handleDeleteOverride(ov.id)}
                                    >
                                      <Trash2 size={12} />
                                    </button>
                                  </div>
                                  <div className="badge badge-amber mb-2 w-max text-[10px]">
                                    Dialihkan
                                  </div>
                                  <div className="text-xs font-medium text-[var(--text-1)] leading-relaxed">
                                    {new Date(ov.replacement_date).toLocaleDateString('id-ID', {
                                      weekday: 'long',
                                      day: 'numeric',
                                      month: 'long',
                                    })}
                                    <br />
                                    {ov.new_start_time.slice(0, 5)} - {ov.new_end_time.slice(0, 5)}{' '}
                                    • R. {ov.new_room}
                                  </div>
                                  {ov.reason && (
                                    <div className="mt-1 text-[11px] text-[var(--text-3)] italic">
                                      Ket: {ov.reason}
                                    </div>
                                  )}
                                </div>
                              ))}
                            </div>
                          )}
                        </td>
                        <td className="align-top text-right">
                          <button
                            className="btn btn-ghost btn-sm border-[var(--border)]"
                            onClick={() => openOverrideModal(schedule)}
                          >
                            <PlusCircle size={14} /> Atur Pengganti
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </GlassCard>
        </AnimatedSection>

        {/* Override Modal */}
        {showOverrideModal && editingSchedule && (
          <div
            className="modal-backdrop bg-black/80 backdrop-blur-sm"
            onClick={(e) => e.target === e.currentTarget && setShowOverrideModal(false)}
          >
            <AnimatedSection className="w-full max-w-[500px]">
              <GlassCard className="p-8 border border-[var(--border2)]">
                <div className="flex justify-between items-center mb-6">
                  <h2 className="text-xl font-bold text-[var(--text-1)]">
                    {editingOverrideId ? 'Edit Perubahan Jadwal' : 'Buat Kelas Pengganti'}
                  </h2>
                  <button
                    onClick={() => setShowOverrideModal(false)}
                    className="text-[var(--text-3)] hover:text-[var(--text-1)]"
                  >
                    <X size={20} />
                  </button>
                </div>
                <form onSubmit={handleSaveOverride} className="space-y-5">
                  <div className="bg-[var(--surface2)] p-4 rounded-xl border border-[var(--border)]">
                    <p className="text-xs text-[var(--text-3)] uppercase font-bold tracking-wider mb-1">
                      Mata Kuliah
                    </p>
                    <p className="text-sm font-semibold text-[var(--text-1)]">
                      {editingSchedule.course_name}
                    </p>
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <label className="input-label">Tgl. Asal (Ditiadakan)</label>
                      <input
                        type="date"
                        className="input bg-[var(--bg)]"
                        value={overrideForm.original_date}
                        onChange={(e) =>
                          setOverrideForm({ ...overrideForm, original_date: e.target.value })
                        }
                        required
                      />
                    </div>
                    <div>
                      <label className="input-label">Tgl. Baru (Pengganti)</label>
                      <input
                        type="date"
                        className="input border-[var(--accent)] bg-[var(--accent-bg)]"
                        value={overrideForm.replacement_date}
                        onChange={(e) =>
                          setOverrideForm({ ...overrideForm, replacement_date: e.target.value })
                        }
                        required
                      />
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <label className="input-label">Jam Mulai Baru</label>
                      <input
                        type="time"
                        className="input bg-[var(--bg)]"
                        value={overrideForm.new_start_time}
                        onChange={(e) =>
                          setOverrideForm({ ...overrideForm, new_start_time: e.target.value })
                        }
                        required
                      />
                    </div>
                    <div>
                      <label className="input-label">Jam Selesai Baru</label>
                      <input
                        type="time"
                        className="input bg-[var(--bg)]"
                        value={overrideForm.new_end_time}
                        onChange={(e) =>
                          setOverrideForm({ ...overrideForm, new_end_time: e.target.value })
                        }
                        required
                      />
                    </div>
                  </div>
                  <div>
                    <label className="input-label">Ruangan Baru</label>
                    <input
                      type="text"
                      className="input bg-[var(--bg)]"
                      value={overrideForm.new_room}
                      onChange={(e) =>
                        setOverrideForm({ ...overrideForm, new_room: e.target.value })
                      }
                      required
                    />
                  </div>
                  <div>
                    <label className="input-label">Alasan (Opsional)</label>
                    <textarea
                      className="input bg-[var(--bg)] resize-none"
                      value={overrideForm.reason}
                      onChange={(e) =>
                        setOverrideForm({ ...overrideForm, reason: e.target.value })
                      }
                      rows={2}
                      placeholder="Misal: Dosen berhalangan dinas..."
                    />
                  </div>
                  <div className="flex gap-3 pt-4">
                    <button type="submit" className="btn btn-accent flex-1 justify-center py-3">
                      {editingOverrideId ? 'Update Jadwal' : 'Simpan & Publikasikan'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost border-[var(--border)] px-6"
                      onClick={() => setShowOverrideModal(false)}
                    >
                      Batal
                    </button>
                  </div>
                </form>
              </GlassCard>
            </AnimatedSection>
          </div>
        )}
      </div>
    </div>
  );
}
