"use client";

import { useEffect, useRef } from "react";


type GoogleCredentialResponse = { credential?: string };

type GoogleAccounts = {
  id: {
    initialize(options: { client_id: string; callback: (response: GoogleCredentialResponse) => void }): void;
    renderButton(
      target: HTMLElement,
      options: {
        type: "standard";
        theme: "outline";
        size: "large";
        text: "signin_with" | "signup_with";
        shape: "rectangular";
        logo_alignment: "left";
        width: number;
      },
    ): void;
  };
};

declare global {
  interface Window {
    google?: { accounts: GoogleAccounts };
  }
}

let googleScript: Promise<void> | null = null;

function loadGoogleIdentity(): Promise<void> {
  if (window.google?.accounts.id) return Promise.resolve();
  if (googleScript) return googleScript;
  googleScript = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://accounts.google.com/gsi/client";
    script.async = true;
    script.defer = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error("Google sign-in could not be loaded"));
    document.head.appendChild(script);
  }).catch((error) => {
    googleScript = null;
    throw error;
  });
  return googleScript;
}

function GoogleMark() {
  return <svg aria-hidden="true" viewBox="0 0 18 18" width="18" height="18">
    <path fill="#4285F4" d="M17.64 9.205c0-.64-.057-1.252-.164-1.84H9v3.48h4.844a4.14 4.14 0 0 1-1.797 2.716v2.258h2.909c1.702-1.567 2.684-3.875 2.684-6.614Z" />
    <path fill="#34A853" d="M9 18c2.43 0 4.467-.806 5.956-2.181l-2.91-2.258c-.805.54-1.834.859-3.046.859-2.344 0-4.328-1.585-5.037-3.714H.957v2.332A9 9 0 0 0 9 18Z" />
    <path fill="#FBBC05" d="M3.963 10.706A5.41 5.41 0 0 1 3.682 9c0-.592.102-1.167.281-1.706V4.962H.957A9 9 0 0 0 0 9c0 1.452.347 2.827.957 4.038l3.006-2.332Z" />
    <path fill="#EA4335" d="M9 3.58c1.322 0 2.508.454 3.44 1.345l2.581-2.582C13.463.891 11.426 0 9 0A9 9 0 0 0 .957 4.962l3.006 2.332C4.672 5.165 6.656 3.58 9 3.58Z" />
  </svg>;
}

export function GoogleSignInButton({
  clientId,
  context,
  disabled,
  onCredential,
  onError,
}: {
  clientId: string | null;
  context: "signin" | "register";
  disabled: boolean;
  onCredential: (credential: string) => void;
  onError: (message: string) => void;
}) {
  const target = useRef<HTMLDivElement>(null);
  const callback = useRef(onCredential);
  const errorCallback = useRef(onError);

  useEffect(() => {
    callback.current = onCredential;
    errorCallback.current = onError;
  }, [onCredential, onError]);

  useEffect(() => {
    if (!clientId || !target.current) return;
    const container = target.current;
    let cancelled = false;
    let lastWidth = 0;

    function render() {
      if (cancelled || !container || !window.google?.accounts.id) return;
      const width = Math.max(180, Math.min(400, Math.floor(container.getBoundingClientRect().width)));
      if (width === lastWidth) return;
      lastWidth = width;
      container.replaceChildren();
      window.google.accounts.id.renderButton(container, {
        type: "standard",
        theme: "outline",
        size: "large",
        text: context === "signin" ? "signin_with" : "signup_with",
        shape: "rectangular",
        logo_alignment: "left",
        width,
      });
    }

    let observer: ResizeObserver | null = null;
    loadGoogleIdentity().then(() => {
      if (cancelled || !window.google?.accounts.id) return;
      window.google.accounts.id.initialize({
        client_id: clientId,
        callback: (response) => {
          if (response.credential) callback.current(response.credential);
          else errorCallback.current("Google returned no identity credential");
        },
      });
      render();
      observer = new ResizeObserver(render);
      observer.observe(container);
    }).catch((reason) => {
      if (!cancelled) errorCallback.current(reason instanceof Error ? reason.message : "Google sign-in could not be loaded");
    });
    return () => {
      cancelled = true;
      observer?.disconnect();
      container.replaceChildren();
    };
  }, [clientId, context]);

  if (!clientId) {
    return <button className="google-fallback-button" type="button" disabled={disabled} onClick={() => onError("Google sign-in needs a configured Google OAuth client ID.")}><GoogleMark /><span>Continue with Google</span></button>;
  }
  return <div className={`google-button-host ${disabled ? "disabled" : ""}`} ref={target} aria-busy={disabled} />;
}
