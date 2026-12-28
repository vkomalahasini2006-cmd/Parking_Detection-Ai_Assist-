import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../../context/AuthContext";
import { loginWithGoogle } from "../../services/authApi";

const CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID;
const SCRIPT = "https://accounts.google.com/gsi/client";

/** Google sign-in: Google hands an ID token to the callback, and the backend verifies it. */
export default function GoogleButton() {
  const holder = useRef(null);
  const navigate = useNavigate();
  const { setAuthSession } = useAuth();
  const [error, setError] = useState("");

  // Kept in a ref so the Google button is only set up once.
  const onCredential = useRef(null);
  onCredential.current = async ({ credential }) => {
    setError("");
    try {
      const result = await loginWithGoogle(credential);
      setAuthSession({ user: result.user, token: result.token });
      navigate("/app/dashboard", { replace: true });
    } catch (err) {
      setError(err.message || "Google sign-in failed.");
    }
  };

  useEffect(() => {
    if (!CLIENT_ID) return undefined;
    let script = document.querySelector(`script[src="${SCRIPT}"]`);
    if (!script) {
      script = document.createElement("script");
      script.src = SCRIPT;
      script.async = true;
      document.head.appendChild(script);
    }
    const render = () => {
      if (!window.google?.accounts?.id || !holder.current) return;
      window.google.accounts.id.initialize({
        client_id: CLIENT_ID,
        callback: (response) => onCredential.current(response),
      });
      window.google.accounts.id.renderButton(holder.current, {
        theme: "filled_black",
        size: "large",
        text: "continue_with",
        width: Math.min(holder.current.offsetWidth || 320, 400),
      });
    };
    if (window.google?.accounts?.id) render();
    else script.addEventListener("load", render);
    return () => script.removeEventListener("load", render);
  }, []);

  if (!CLIENT_ID) return null;

  return (
    <div className="mt-5 space-y-3">
      <p className="text-center text-xs text-muted">or</p>
      <div ref={holder} className="flex min-h-[44px] justify-center" />
      {error && <p role="alert" className="text-center text-xs text-[#FCA5A5]">{error}</p>}
    </div>
  );
}
