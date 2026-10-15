"use client";

import { useEffect, useState } from "react";

type Candidate = {
  latitude: number;
  longitude: number;
  nearby_place: string;
  place_country: string;
  distance_to_place_km: number;
};
type Prediction = { candidates: Candidate[]; elapsed_ms: number };

function coordinates(c: Candidate) {
  const lat = Math.abs(c.latitude).toFixed(4) + "° " + (c.latitude >= 0 ? "N" : "S");
  const lon = Math.abs(c.longitude).toFixed(4) + "° " + (c.longitude >= 0 ? "E" : "W");
  return lat + "  " + lon;
}

function Globe() {
  return (
    <svg
      viewBox="0 0 48 48"
      width="38"
      height="38"
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.2"
    >
      <g transform="rotate(-25 24 24)">
        <circle cx="24" cy="24" r="19" />
        <ellipse cx="24" cy="24" rx="9" ry="19" />
        <ellipse cx="24" cy="24" rx="19" ry="8" />
      </g>
      <circle cx="38" cy="11" r="5" fill="#77f1ce" stroke="#0e0e21" />
    </svg>
  );
}

function Atlas({ point, rank }: { point?: Candidate; rank: number }) {
  const [zoom, setZoom] = useState(1);
  const x = point ? (point.longitude + 180) / 360 : 0.5;
  const y = point ? (90 - point.latitude) / 180 : 0.5;
  const center = (v: number) => Math.max(1 - zoom, Math.min(0, 0.5 - zoom * v));
  return (
    <div className="atlas" aria-label="World map">
      <div
        className="land"
        style={{
          width: zoom * 100 + "%",
          height: zoom * 100 + "%",
          left: center(x) * 100 + "%",
          top: center(y) * 100 + "%",
        }}
      >
        {point && (
          <span className="pin" style={{ left: x * 100 + "%", top: y * 100 + "%" }}>
            {rank}
          </span>
        )}
      </div>
      {point && (
        <button className="zoom" onClick={() => setZoom(zoom === 1 ? 5 : 1)}>
          {zoom === 1 ? "+ Zoom in" : "− World view"}
        </button>
      )}
    </div>
  );
}

export default function Home() {
  const [status, setStatus] = useState("Connecting");
  const [photo, setPhoto] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);
  const [index, setIndex] = useState(0);
  const selected = result?.candidates[index];

  async function check() {
    try {
      const r = await fetch("/api/health", {
        cache: "no-store",
        signal: AbortSignal.timeout(8000),
      });
      const info = await r.json();
      if (info.service !== "GeoAI" || info.status !== "ok") throw new Error();
      setStatus(info.weights_present ? "API connected" : "Model needed");
    } catch {
      setStatus("API offline");
    }
  }

  useEffect(() => {
    void check();
  }, []);
  useEffect(() => {
    if (!photo) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(photo);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [photo]);

  function choose(file: File | null) {
    if (busy) return;
    setResult(null);
    setIndex(0);
    let message = "";
    if (file && !["image/png", "image/jpeg", "image/webp"].includes(file.type))
      message = "Choose a JPEG, PNG or WebP file.";
    else if (file && file.size > 15 * 1024 ** 2) message = "Choose an image up to 15 MB.";
    setError(message);
    setPhoto(message ? null : file);
  }

  async function predict() {
    if (!photo || busy) return;
    setBusy(true);
    setError("");
    setIndex(0);
    setResult(null);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: photo,
        headers: { "Content-Type": photo.type },
        signal: AbortSignal.timeout(180000),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data?.candidates?.length)
        throw new Error(data?.detail || "Check the FastAPI terminal, then try again.");
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not process the photo.");
      void check();
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto max-w-[1240px] px-5 sm:px-10">
      <header className="flex items-center justify-between py-6">
        <div className="flex items-center gap-2 text-2xl font-bold tracking-tight">
          <Globe />
          GeoAI
        </div>
        <button className="status" title="Refresh connection" onClick={check}>
          <span className={status === "API connected" ? "online" : ""} />
          {status} ↻
        </button>
      </header>
      <section className="pt-8 pb-7">
        <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">Where was this taken?</h1>
        <p className="mt-3 text-slate-300">
          Try a street scene or landscape. Your photo stays on this computer.
        </p>
      </section>
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.65fr)]">
        <section className="panel">
          <div className="flex items-center justify-between mb-4">
            <h2>Your photo</h2>
            {photo && (
              <button className="link" disabled={busy} onClick={() => choose(null)}>
                Clear
              </button>
            )}
          </div>
          <label
            className="drop"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]);
            }}
          >
            <input
              type="file"
              aria-label="Choose photo"
              className="sr-only"
              disabled={busy}
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => {
                if (e.target.files?.[0]) choose(e.target.files[0]);
                e.target.value = "";
              }}
            />
            {preview ? (
              <img
                className="absolute inset-0 size-full object-contain"
                src={preview}
                alt="Selected photo"
                onError={() => {
                  setPhoto(null);
                  setError("Unable to read the photo. Try another file.");
                }}
              />
            ) : (
              <>
                <svg
                  width="52"
                  height="52"
                  viewBox="0 0 48 48"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <rect x="5" y="6" width="38" height="36" rx="7" />
                  <path d="M6 35l11-13 10 12 6-7 9 10" />
                  <circle cx="31" cy="16" r="4" />
                </svg>
                <strong className="mt-4 text-white">Choose or drop a photo</strong>
                <span className="text-sm mt-1 text-slate-400">JPEG, PNG or WebP · up to 15 MB</span>
              </>
            )}
          </label>
          <p className="my-3 truncate text-sm text-slate-400">
            {photo?.name ?? "Outdoor photos with clear landmarks work best."}
          </p>
          <button
            className="primary"
            disabled={!photo || busy || status !== "API connected"}
            onClick={predict}
          >
            {busy ? "Locating…" : "Predict location →"}
          </button>
          {error && (
            <p role="alert" className="mt-3 text-orange-200">
              {error}
            </p>
          )}
          <div className="message" role="status">
            {status === "API offline" && (
              <>
                Start FastAPI on port 8000, then{" "}
                <button className="link" onClick={check}>
                  retry
                </button>
                .
              </>
            )}
            {status === "Model needed" && (
              <>
                In the project folder, run{" "}
                <code>uv run --locked --extra ml python -m scripts.setup_model</code> and{" "}
                <button className="link" onClick={check}>
                  refresh
                </button>
                .
              </>
            )}
            {busy && "The first photo takes longer while the model loads."}
            {status === "API connected" &&
              !busy &&
              (result
                ? "Select another photo to try again."
                : "The model uses image pixels only. GPS tags are ignored.")}
          </div>
        </section>
        <section className="panel">
          <div className="flex items-center justify-between mb-4">
            <h2>
              {selected ? (index ? "Alternative estimate" : "Best estimate") : "Location estimates"}
            </h2>
            {result && (
              <span className="text-sm text-slate-400">
                {(result.elapsed_ms / 1000).toFixed(2)} s
              </span>
            )}
          </div>
          <Atlas point={selected} rank={index + 1} key={result ? "result" : "empty"} />
          {selected && result ? (
            <>
              <div className="flex items-center flex-wrap justify-between gap-2 mt-4">
                <div>
                  <p className="font-mono font-medium">{coordinates(selected)}</p>
                  <p className="text-sm text-slate-300 mt-1">
                    {selected.distance_to_place_km} km from {selected.nearby_place},{" "}
                    {selected.place_country}
                  </p>
                </div>
                <a
                  className="link"
                  href={
                    "https://www.openstreetmap.org/?mlat=" +
                    selected.latitude +
                    "&mlon=" +
                    selected.longitude +
                    "#map=9/" +
                    selected.latitude +
                    "/" +
                    selected.longitude
                  }
                  target="_blank"
                  rel="noreferrer"
                >
                  Open map →
                </a>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 mt-5">
                {result.candidates.map((c, i) => (
                  <button
                    key={i}
                    aria-pressed={i === index}
                    className="choice"
                    onClick={() => setIndex(i)}
                  >
                    <span>{i + 1}</span>{" "}
                    <div>
                      <strong>{c.nearby_place}</strong>
                      <small>{c.place_country}</small>
                    </div>
                  </button>
                ))}
              </div>
              <p className="message">
                Ranked map areas can overlap. Labels show nearby towns or cities. The distance is
                from the estimated pin to that place.
              </p>
            </>
          ) : (
            <p className="mt-6 text-slate-400 text-sm">
              {busy
                ? "Comparing the photo with learned features of 11,399 regions…"
                : "The three highest-ranked areas will appear here. Select one to see its coordinates."}
            </p>
          )}
        </section>
      </div>
      <footer className="py-6 text-xs text-slate-400">
        OSV-5M · PyTorch CPU &nbsp; / &nbsp; Map and places by Natural Earth &nbsp; / &nbsp;
        Estimates can be thousands of kilometers off.
      </footer>
    </main>
  );
}
