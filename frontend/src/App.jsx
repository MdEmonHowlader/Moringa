import { useEffect, useRef, useState } from "react";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

function formatConfidence(value) {
  if (typeof value !== "number") return "-";
  return `${(value * 100).toFixed(2)}%`;
}

export default function App() {
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [symptomText, setSymptomText] = useState("");
  const [advice, setAdvice] = useState(null);
  const [adviceLoading, setAdviceLoading] = useState(false);
  const [classInfo, setClassInfo] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  useEffect(() => {
    let isMounted = true;

    async function loadClasses() {
      try {
        const response = await fetch(`${API_BASE_URL}/classes`);
        if (!response.ok) {
          throw new Error("Failed to fetch classes");
        }
        const data = await response.json();
        if (isMounted) {
          setClassInfo(data.classes || []);
        }
      } catch {
        if (isMounted) {
          setClassInfo([]);
        }
      }
    }

    loadClasses();

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  function stopLiveCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }

  async function startLiveCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError("Live camera is not supported in this browser.");
      return;
    }

    try {
      setCameraError("");
      stopLiveCamera();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOpen(true);

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
    } catch {
      setCameraError("Camera permission denied or camera unavailable.");
    }
  }

  function captureFromLiveCamera() {
    const video = videoRef.current;
    if (!video) {
      setCameraError("Camera frame is not ready yet.");
      return;
    }

    const width = video.videoWidth || 1280;
    const height = video.videoHeight || 720;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;

    const context = canvas.getContext("2d");
    if (!context) {
      setCameraError("Unable to capture from camera.");
      return;
    }

    context.drawImage(video, 0, 0, width, height);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setCameraError("Failed to create image from camera capture.");
          return;
        }

        const file = new File([blob], `live-capture-${Date.now()}.jpg`, {
          type: "image/jpeg",
        });
        setIncomingFile(file);
        stopLiveCamera();
      },
      "image/jpeg",
      0.92,
    );
  }

  function setIncomingFile(file) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setPrediction(null);
    setAdvice(null);
    setError("");
  }

  function onDrop(event) {
    event.preventDefault();
    setIsDragging(false);

    const [file] = event.dataTransfer.files || [];
    setIncomingFile(file);
  }

  async function runPrediction() {
    if (!selectedFile) {
      setError("Please drag and drop an image first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      setLoading(true);
      setError("");
      setPrediction(null);
      setAdvice(null);

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Prediction failed.");
      }

      const data = await response.json();
      setPrediction(data);

      setAdviceLoading(true);
      const explainResponse = await fetch(`${API_BASE_URL}/explain`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          predicted_class: data.predicted_class,
          confidence: data.confidence,
          user_description: symptomText,
        }),
      });

      if (explainResponse.ok) {
        const explainData = await explainResponse.json();
        setAdvice(explainData);
      }
    } catch (err) {
      setError(err.message || "Prediction failed.");
    } finally {
      setLoading(false);
      setAdviceLoading(false);
    }
  }

  return (
    <div className="page">
      <div className="bg-shape bg-shape-one" />
      <div className="bg-shape bg-shape-two" />

      <main className="container">
        <section className="headline">
          <p className="eyebrow">Moringa Leaf Analysis</p>
          <h1>Disease Detection with Your YOLO Model</h1>
          <p className="subtitle">
            Drag and drop a moringa leaf image to detect which disease class it
            belongs to.
          </p>
        </section>

        <section className="panel-grid">
          <article className="card uploader-card">
            <h2>Upload Leaf Image</h2>
            <div
              className={`dropzone ${isDragging ? "active" : ""}`}
              onDragOver={(event) => {
                event.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={onDrop}
            >
              <input
                id="filePicker"
                className="hidden-input"
                type="file"
                accept="image/*"
                onChange={(event) => setIncomingFile(event.target.files?.[0])}
              />
              <input
                id="cameraPicker"
                className="hidden-input"
                type="file"
                accept="image/*"
                capture="environment"
                onChange={(event) => setIncomingFile(event.target.files?.[0])}
              />
              <p className="dropzone-title">Drop image here</p>
              <p className="dropzone-subtitle">or browse file / take photo</p>
              <div className="action-row">
                <label className="browse-btn" htmlFor="filePicker">
                  Choose File
                </label>
                <label className="browse-btn secondary" htmlFor="cameraPicker">
                  Take Photo
                </label>
                <button
                  type="button"
                  className="browse-btn ghost"
                  onClick={startLiveCamera}
                >
                  Live Camera
                </button>
              </div>
            </div>

            {cameraOpen ? (
              <div className="camera-card">
                <video
                  ref={videoRef}
                  className="camera-video"
                  playsInline
                  muted
                  autoPlay
                />
                <div className="camera-actions">
                  <button
                    type="button"
                    className="browse-btn"
                    onClick={captureFromLiveCamera}
                  >
                    Capture
                  </button>
                  <button
                    type="button"
                    className="browse-btn ghost"
                    onClick={stopLiveCamera}
                  >
                    Close
                  </button>
                </div>
              </div>
            ) : null}

            {cameraError ? <p className="error-msg">{cameraError}</p> : null}

            <div className="symptom-block">
              <p className="label label-plain">
                Describe the symptoms (optional)
              </p>
              <textarea
                className="symptom-input"
                value={symptomText}
                onChange={(event) => setSymptomText(event.target.value)}
                placeholder="Example: dark spots are increasing from leaf edge and spreading quickly"
              />
            </div>

            {selectedFile ? (
              <div className="file-meta">
                <strong>Selected:</strong> {selectedFile.name}
              </div>
            ) : null}

            <button
              className="predict-btn"
              type="button"
              onClick={runPrediction}
              disabled={loading}
            >
              {loading ? "Detecting..." : "Detect Disease"}
            </button>

            {error ? <p className="error-msg">{error}</p> : null}
          </article>

          <article className="card result-card">
            <h2>Prediction Result</h2>

            {previewUrl ? (
              <img
                className="preview-image"
                src={previewUrl}
                alt="Leaf preview"
              />
            ) : null}

            {prediction ? (
              <div className="prediction-box">
                <p className="label">Predicted Class</p>
                <h3>{prediction.predicted_class || "Unknown"}</h3>
                <p className="confidence">
                  Confidence: {formatConfidence(prediction.confidence)}
                </p>

                {Array.isArray(prediction.predictions) &&
                prediction.predictions.length > 0 ? (
                  <div className="top-list">
                    <p className="label">Top Predictions</p>
                    {prediction.predictions.map((item) => (
                      <div
                        className="row"
                        key={`${item.class_id}-${item.class_name}`}
                      >
                        <span>{item.class_name}</span>
                        <span>{formatConfidence(item.confidence)}</span>
                      </div>
                    ))}
                  </div>
                ) : null}

                {Array.isArray(prediction.detections) &&
                prediction.detections.length > 0 ? (
                  <div className="top-list">
                    <p className="label">Detections</p>
                    {prediction.detections.map((item, index) => (
                      <div className="row" key={`${item.class_id}-${index}`}>
                        <span>{item.class_name}</span>
                        <span>{formatConfidence(item.confidence)}</span>
                      </div>
                    ))}
                  </div>
                ) : null}

                {adviceLoading ? (
                  <p className="muted">Preparing cause and solution...</p>
                ) : null}

                {advice ? (
                  <div className="advice-box">
                    <p className="label">Problem</p>
                    <p className="advice-text">{advice.problem}</p>

                    <p className="label">Cause</p>
                    <p className="advice-text">{advice.cause}</p>

                    <p className="label">How to stop spread</p>
                    {Array.isArray(advice.spread_control)
                      ? advice.spread_control.map((item) => (
                          <p key={item} className="list-line">
                            - {item}
                          </p>
                        ))
                      : null}

                    {advice.user_description ? (
                      <p className="user-note">
                        <strong>Your note:</strong> {advice.user_description}
                      </p>
                    ) : null}
                  </div>
                ) : null}
              </div>
            ) : (
              <p className="muted">
                No prediction yet. Upload an image and click Detect Disease.
              </p>
            )}
          </article>
        </section>

        <section className="card classes-card">
          <h2>Detected Classes in Model</h2>
          {classInfo.length > 0 ? (
            <div className="chips">
              {classInfo.map((item) => (
                <span key={item} className="chip">
                  {item}
                </span>
              ))}
            </div>
          ) : (
            <p className="muted">
              Class list will appear after backend loads model successfully.
            </p>
          )}
        </section>
      </main>
    </div>
  );
}
