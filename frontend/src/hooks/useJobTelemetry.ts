import { useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type { JobRecord, TelemetryMessage } from "../types/fluxtomo";

export interface TelemetryPoint {
  ts: number;
  stage: string;
  progress: number;
  meanJumps?: number;
  meanPlm?: number;
}

export function useJobTelemetry(
  activeJob: JobRecord | null,
  onJobDone: (jobId: string) => void
) {
  const [liveMsg, setLiveMsg] = useState<TelemetryMessage | null>(null);
  const [history, setHistory] = useState<TelemetryPoint[]>([]);

  useEffect(() => {
    if (!activeJob) {
      setLiveMsg(null);
      setHistory([]);
      return;
    }

    if (activeJob.status === "completed" || activeJob.status === "failed") {
      setLiveMsg({
        job_id: activeJob.job_id,
        status: activeJob.status,
        stage: activeJob.stage,
        progress: activeJob.progress,
        error: activeJob.error_message,
      });
      return;
    }

    let closed = false;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/jobs/${activeJob.job_id}`;
    const ws = new WebSocket(wsUrl);

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as TelemetryMessage;
        setLiveMsg(msg);
        setHistory((prev) => [
          ...prev.slice(-40),
          {
            ts: Date.now(),
            stage: msg.stage,
            progress: msg.progress,
            meanJumps: msg.metrics?.mean_pair_jumps,
            meanPlm: msg.metrics?.mean_direct_plm,
          },
        ]);
        if (msg.status === "completed" || msg.status === "failed") {
          onJobDone(activeJob.job_id);
        }
      } catch {
        // Ignore malformed telemetry frame
      }
    };

    // Fallback poll ensures reliability behind reverse proxies
    const poll = window.setInterval(async () => {
      if (closed) return;
      try {
        const latest = await apiClient.getJob(activeJob.job_id);
        setLiveMsg((prev) => ({
          job_id: latest.job_id,
          status: latest.status,
          stage: latest.stage,
          progress: latest.progress,
          metrics: prev?.metrics,
          error: latest.error_message,
        }));
        if (latest.status === "completed" || latest.status === "failed") {
          window.clearInterval(poll);
          onJobDone(latest.job_id);
        }
      } catch {
        // Transient network error ignored
      }
    }, 1500);

    return () => {
      closed = true;
      window.clearInterval(poll);
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  }, [activeJob?.job_id, activeJob?.status]);

  return { liveMsg, history };
}
