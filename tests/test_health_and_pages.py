from helpers import MODEL_DIR, make_client, require_real_model


def test_health_ok_without_model():
    r = make_client().get("/api/health")
    body = r.get_json()
    assert r.status_code == 200
    assert body["status"] == "ok" and body["app"] == "Isha"
    assert body["model"]["available"] is False
    assert body["model"]["reason"] == "model_missing"


def test_status_reports_limits_and_model():
    body = make_client().get("/api/status").get_json()
    assert body["model"]["available"] is False
    assert body["limits"]["max_frames"] == 240
    assert body["limits"]["frame_interval_seconds"] == 1.0          # initial default: 1 frame per second
    assert body["limits"]["sampling_options_seconds"] == [1.0, 0.5, 0.25]
    assert body["supported_signs"] == []                              # no model, so nothing is claimed as supported


def test_index_renders_main_screen_with_isha_branding():
    r = make_client().get("/")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert "<h1>Isha</h1>" in html
    assert "Sign to speech" in html and "Speech to captions" in html
    for control in ("btn-rec-start", "btn-rec-stop", "btn-listen-start", "btn-listen-stop"):
        assert f'id="{control}"' in html
    assert "not an offline feature" in html          # speech-recognition disclosure
    assert "sparsha" not in html.lower()


def test_static_assets_are_served():
    c = make_client()
    for path in ("/static/css/isha.css", "/static/js/app.js", "/static/js/captions.js"):
        assert c.get(path).status_code == 200, path


def test_security_headers_present():
    h = make_client().get("/").headers
    assert "script-src 'self'" in h["Content-Security-Policy"]
    assert "camera=(self)" in h["Permissions-Policy"]
    assert h["X-Content-Type-Options"] == "nosniff"


def test_unknown_api_route_returns_json_404():
    r = make_client().get("/api/nope")
    assert r.status_code == 404 and r.get_json()["error"] == "not_found"


def test_wrong_method_returns_json_405():
    r = make_client().get("/api/sign/recognize")
    assert r.status_code == 405 and r.get_json()["error"] == "method_not_allowed"


def test_health_and_status_with_the_real_image_model_loaded():
    require_real_model()
    from app.main import create_app
    c = create_app(test_config={"TESTING": True, "MODEL_DIR": str(MODEL_DIR)}).test_client()
    body = c.get("/api/health").get_json()
    assert body["status"] == "ok" and body["model"] == {
        "available": True, "reason": None, "message": "Sign recognition model loaded.", "labels_count": 44}
    status = c.get("/api/status").get_json()
    assert len(status["supported_signs"]) == 44 and status["supported_signs"][0] == "again"


def test_health_reports_model_missing_for_an_empty_model_dir(tmp_path):
    from app.main import create_app
    c = create_app(test_config={"TESTING": True, "MODEL_DIR": str(tmp_path)}).test_client()
    r = c.get("/api/health")
    body = r.get_json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["model"]["available"] is False and body["model"]["reason"] == "model_missing"
    assert c.get("/api/status").get_json()["supported_signs"] == []


def test_health_reports_hand_model_is_not_required(tmp_path):
    """A directory with only the old landmark file must not make the app look like it has a model."""
    from app.main import create_app
    (tmp_path / "hand_landmarker.task").write_bytes(b"x")
    c = create_app(test_config={"TESTING": True, "MODEL_DIR": str(tmp_path)}).test_client()
    assert c.get("/api/health").get_json()["model"]["reason"] == "model_missing"
