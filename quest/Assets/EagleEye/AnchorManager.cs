using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using UnityEngine;

namespace EagleEye
{
    /// Owns the house-frame spatial anchor: loads the saved one on start; holding left grip + X
    /// for 2 s places a new upright anchor at the left controller and saves it. Replacing the
    /// anchor moves the house frame, so every camera must be recalibrated afterwards.
    public class AnchorManager : MonoBehaviour
    {
        const string Key = "anchorUuid";
        const float HoldSeconds = 2f;
        const double LocalizeS = 10;
        const int RetryMs = 2000;

        [SerializeField] OVRCameraRig rig;
        [SerializeField] GameObject gizmoPrefab; // optional; a small axis gizmo is built if null

        OVRSpatialAnchor _anchor;
        float _gripHeld;
        bool _busy;

        public Transform Anchor => IsLocalized ? _anchor.transform : null;
        public bool IsLocalized => _anchor != null && _anchor.Localized;
        public string Status { get; private set; } = "starting";
        /// An anchor was placed before, so it only has to be found again.
        public bool Saved { get; private set; }
        /// How far the hold that places a new anchor is, 0 to 1.
        public float Hold => Mathf.Clamp01(_gripHeld / HoldSeconds);

        async void Start()
        {
            var saved = PlayerPrefs.GetString(Key, "");
            if (!Guid.TryParse(saved, out var uuid)) { Status = "no anchor yet"; return; }

            Saved = true;
            Status = "looking for the saved anchor";
            // A and B do nothing until it is found, so never give up: trying once meant restarting the app to try again
            while (this != null && _anchor == null)
            {
                try { if (!_busy) await Load(uuid); }
                catch (Exception e) { Debug.LogException(e); }  // still worth another try
                await Task.Delay(RetryMs);
            }
        }

        async Task Load(Guid uuid)
        {
            var unbound = new List<OVRSpatialAnchor.UnboundAnchor>();
            var result = await OVRSpatialAnchor.LoadUnboundAnchorsAsync(new[] { uuid }, unbound);
            var found = result.Success && unbound.Count > 0;
            var ok = found && (unbound[0].Localized || await unbound[0].LocalizeAsync(LocalizeS));
            if (this == null || _busy || _anchor != null) return;  // a new one is being placed meanwhile
            if (!ok) { Status = found ? "saved anchor not recognized yet, still looking" : "saved anchor not loaded yet, still trying"; return; }
            _anchor = MakeAnchorObject(Vector3.zero, Quaternion.identity);
            unbound[0].BindTo(_anchor);
            Status = "anchor loaded";
        }

        void Update()
        {
            _gripHeld = Buttons.LeftGrip > 0.8f && Buttons.X ? _gripHeld + Time.deltaTime : 0f; // deliberate combo: moving the frame invalidates calibration
            if (_gripHeld >= HoldSeconds && !_busy) { _gripHeld = float.MinValue; Place(); }
        }

        async void Place()
        {
            _busy = true;
            Status = "placing anchor";
            var c = rig.leftControllerAnchor;
            var pos = c.position;                                     // read the pose before any await
            var yaw = Quaternion.Euler(0f, c.rotation.eulerAngles.y, 0f); // upright: yaw only

            var fresh = MakeAnchorObject(pos, yaw);
            if (!await fresh.WhenLocalizedAsync()) { Destroy(fresh.gameObject); Status = "anchor failed to localize (old one kept)"; _busy = false; return; }
            var saved = await fresh.SaveAnchorAsync();
            if (!saved.Success) { Destroy(fresh.gameObject); Status = "anchor save failed (old one kept): " + saved.Status; _busy = false; return; }

            var old = _anchor;
            _anchor = fresh;                                          // swap only once the new anchor is saved
            PlayerPrefs.SetString(Key, fresh.Uuid.ToString());
            PlayerPrefs.Save();
            if (old != null)
            {
                await old.EraseAnchorAsync();
                Destroy(old.gameObject);
                Status = "anchor replaced: recalibrate camera";
            }
            else Status = "anchor placed + saved";
            _busy = false;
        }

        OVRSpatialAnchor MakeAnchorObject(Vector3 pos, Quaternion rot)
        {
            var go = new GameObject("HouseAnchor");
            go.transform.SetPositionAndRotation(pos, rot);
            if (gizmoPrefab != null) Instantiate(gizmoPrefab, go.transform);
            else BuildGizmo(go.transform);
            return go.AddComponent<OVRSpatialAnchor>();
        }

        static void BuildGizmo(Transform parent)
        {
            void Axis(Vector3 dir, Color col)
            {
                var a = GameObject.CreatePrimitive(PrimitiveType.Cube);
                Destroy(a.GetComponent<Collider>());
                a.transform.SetParent(parent, false);
                a.transform.localScale = dir * 0.1f + Vector3.one * 0.005f;
                a.transform.localPosition = dir * 0.05f;
                a.GetComponent<Renderer>().material.color = col;
            }
            Axis(Vector3.right, Color.red);
            Axis(Vector3.up, Color.green);
            Axis(Vector3.forward, Color.blue);
        }
    }
}
