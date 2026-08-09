// API base URL for the coral health backend.
//
// Empty string = same-origin (default). This is correct when the frontend
// is served BY the same Flask app as the API (e.g. local `python app.py`,
// or any monolithic deployment). If the frontend is deployed separately
// from the backend (e.g. a static site host + a separate API host), set
// this to the backend's full origin, e.g.:
//   window.CORAL_API_BASE = "https://coral-backend.onrender.com";
//
// In a separate-static-site deployment, this file is regenerated at build
// time from the CORAL_API_BASE environment variable (see render.yaml) --
// this checked-in copy is only the same-origin default for local/dev use.
window.CORAL_API_BASE = "";
