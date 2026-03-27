import { useState, useRef } from 'react';
import { UploadCloud, Leaf, AlertCircle, CheckCircle2, Loader2, Image as ImageIcon } from 'lucide-react';
import './index.css';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef(null);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const selectedFile = e.dataTransfer.files[0];
      handleFileSelection(selectedFile);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  };

  const handleFileSelection = (selectedFile) => {
    // Reset states
    setResult(null);
    setError(null);
    
    // Check if it's an image
    if (!selectedFile.type.match('image.*')) {
      setError("Please select a valid image file (JPG or PNG)");
      return;
    }

    setFile(selectedFile);
    
    // Create preview
    const reader = new FileReader();
    reader.onload = (e) => {
      setPreview(e.target.result);
    };
    reader.readAsDataURL(selectedFile);
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const apiBaseUrl = import.meta.env.VITE_API_URL || 'http://localhost:5000';
      const response = await fetch(`${apiBaseUrl}/api/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || 'Failed to analyze image');
      }

      // Small delay for smooth animation transition
      setTimeout(() => {
        setResult(data);
        setLoading(false);
      }, 500);

    } catch (err) {
      setError(err.message || 'An error occurred while connecting to the server. Make sure the Flask API is running.');
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* Background gradients */}
      <div className="bg-gradient-1"></div>
      <div className="bg-gradient-2"></div>

      <main className="content-wrapper">
        <header className="hero-header">
          <div className="icon-wrapper">
            <Leaf className="hero-icon" size={32} />
          </div>
          <h1>Banana Disease <span>AI Scanner</span></h1>
          <p>Instantly detect up to 7 types of plant diseases with advanced Deep Learning.</p>
        </header>

        <section className="glass-panel main-panel">
          {!preview ? (
            <div 
              className={`upload-zone ${dragActive ? 'active' : ''}`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current.click()}
            >
              <input 
                ref={fileInputRef}
                type="file" 
                accept="image/jpeg, image/png" 
                onChange={handleFileChange} 
                style={{ display: 'none' }} 
              />
              <UploadCloud className="upload-icon" size={48} />
              <h3>Drag & Drop your leaf image</h3>
              <p>or click to browse from device</p>
              <div className="upload-hint">Supports JPG and PNG</div>
            </div>
          ) : (
            <div className="preview-container">
              <div className="preview-image-wrapper">
                <img src={preview} alt="Selected Leaf" className="preview-image" />
                {loading && (
                  <div className="scanning-overlay">
                    <div className="scanner-line"></div>
                  </div>
                )}
              </div>
              
              <div className="preview-actions">
                <button 
                  className="btn-secondary" 
                  onClick={() => { setPreview(null); setFile(null); setResult(null); setError(null); }}
                  disabled={loading}
                >
                  Choose Different Image
                </button>
                <button 
                  className="btn-primary" 
                  onClick={handleAnalyze}
                  disabled={loading}
                >
                  {loading ? (
                    <><Loader2 className="spinner" size={18} /> Analyzing...</>
                  ) : (
                    <><ImageIcon size={18} /> Analyze Leaf</>
                  )}
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="error-card slide-in">
              <AlertCircle className="error-icon" size={24} />
              <div className="error-text">
                <h4>Analysis Failed</h4>
                <p>{error}</p>
              </div>
            </div>
          )}

          {result && !loading && (
            <div className="result-card slide-in">
              <div className="result-header">
                <CheckCircle2 className={`result-icon ${result.class_id === 'banana_healthy_leaf' ? 'healthy' : 'disease'}`} size={32} />
                <div>
                  <h4>Detection Result</h4>
                  <h2 className={result.class_id === 'banana_healthy_leaf' ? 'text-healthy' : 'text-disease'}>
                    {result.class_name}
                  </h2>
                </div>
              </div>

              <div className="confidence-meter">
                <div className="confidence-label">
                  <span>Confidence Score</span>
                  <span>{(result.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="progress-bar-bg">
                  <div 
                    className={`progress-bar-fill ${result.class_id === 'banana_healthy_leaf' ? 'healthy-fill' : 'disease-fill'}`}
                    style={{ width: `${result.confidence * 100}%` }}
                  ></div>
                </div>
              </div>

              {result.class_id !== 'banana_healthy_leaf' && (
                <div className="warning-box">
                  <p>Infection detected. Treatment recommended.</p>
                </div>
              )}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
