using System;
using System.Globalization;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Threading.Tasks;
using Meta.XR;
using UnityEngine;
using UnityEngine.Android;
using UnityEngine.Experimental.Rendering;
using static EagleEye.HeadsetLink;

namespace EagleEye
{
    /// Room scan: Y asks the PC to start/stop a scan. While the PC says a scan is on, posts posed
    /// headset-camera JPEGs (anchor-local Unity pose) to the panel's POST /scan/frame, at most fps
    /// per second with one upload in flight; frames are skipped, not queued, while one uploads.
    /// Outside a scan it posts a single photo when the PC asks for one and the head is fairly still.
    public class ScanCapture : MonoBehaviour
    {
        const float StillMps = 0.15f, StillDps = 15f; // a photo taken in a turn is blurred and its pose is late
        const float PhotoGapS = 5f; // time for the PC to take back its request before another photo goes out

        const string CameraPermission = OVRPermissionsRequester.PassthroughCameraAccessPermission;

        [SerializeField] OVRCameraRig rig;
        [SerializeField] HeadsetLink link;
        [SerializeField] AnchorManager anchors;
        [SerializeField] PassthroughCameraAccess cam;
        [SerializeField] float fps = 3f;
        [SerializeField] int jpegQuality = 80;
        [SerializeField] bool flipRows = false; // set if the check images come out upside down
        [SerializeField] int panelPort = 8080;

        static readonly HttpClient Http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };

        bool _supported, _yWas;
        int _seq;
        volatile bool _uploading;
        volatile string _lastError = "";
        float _next;
        Vector3 _headPos;
        Quaternion _headRot = Quaternion.identity;
        string _url;
        Color32[] _pixels; // reused: the _uploading gate means the previous upload is done with it

        /// What stops photos from being taken or sent; empty when all is well.
        public string Problem { get; private set; } = "";

        void Start()
        {
            _supported = PassthroughCameraAccess.IsSupported; // a JNI call: once is enough
            _url = $"http://{link.pcIp}:{panelPort}/scan/frame";
            if (_supported && !Permission.HasUserAuthorizedPermission(CameraPermission))
                Permission.RequestUserPermission(CameraPermission);
        }

        void Update()
        {
            var y = Buttons.Y;
            if (y && !_yWas) link.SendJson("{\"type\":\"scan\",\"action\":\"toggle\"}");
            _yWas = y;
            var still = HeadStill();

            if (!_supported) { Problem = "headset camera not supported"; return; }
            if (!cam.IsPlaying)
            {
                Problem = !cam.enabled ? "headset camera failed to start"  // PCA disables itself when Play fails
                    : Permission.HasUserAuthorizedPermission(CameraPermission) ? "headset camera starting" : "no camera permission";
                return;
            }
            Problem = link.ScanOn && _lastError != "" ? $"photo not sent: {_lastError}" : "";

            if (!(link.ScanOn || (link.PhotoWanted && still)) || !anchors.IsLocalized || !cam.IsUpdatedThisFrame || _uploading || Time.time < _next) return;
            _next = Time.time + (link.ScanOn ? 1f / fps : PhotoGapS);

            var a = anchors.Anchor;
            var pose = cam.GetCameraPose(); // tracking space: to world, then anchor-local
            var space = rig.trackingSpace;
            var p = a.InverseTransformPoint(space.TransformPoint(pose.position));
            var q = Quaternion.Inverse(a.rotation) * (space.rotation * pose.rotation);
            var floor = a.InverseTransformPoint(space.position).y;
            var k = cam.Intrinsics;
            var size = cam.CurrentResolution;
            if (_pixels == null || _pixels.Length != size.x * size.y) _pixels = new Color32[size.x * size.y];
            cam.GetColors().CopyTo(_pixels); // the native array is reused by the camera: copy it
            var pixels = _pixels;
            var t = (cam.Timestamp - DateTime.UnixEpoch).TotalSeconds;
            var meta = "{\"seq\":" + _seq++ + ",\"t\":" + t.ToString("R", CultureInfo.InvariantCulture) +
                       ",\"focal\":[" + F(k.FocalLength.x) + "," + F(k.FocalLength.y) + "]" +
                       ",\"principal\":[" + F(k.PrincipalPoint.x) + "," + F(k.PrincipalPoint.y) + "]" +
                       ",\"sensor\":[" + k.SensorResolution.x + "," + k.SensorResolution.y + "]" +
                       ",\"size\":[" + size.x + "," + size.y + "]" +
                       ",\"pos\":" + V(p) + ",\"rot\":[" + F(q.x) + "," + F(q.y) + "," + F(q.z) + "," + F(q.w) + "]" +
                       ",\"floor\":" + F(floor) + "}";

            _uploading = true;
            bool flip = flipRows;
            int quality = jpegQuality;
            Task.Run(() => Upload(pixels, size.x, size.y, flip, quality, meta));
        }

        bool HeadStill()
        {
            var head = rig.centerEyeAnchor;
            var moved = Vector3.Distance(head.localPosition, _headPos);
            var turned = Quaternion.Angle(head.localRotation, _headRot);
            _headPos = head.localPosition;
            _headRot = head.localRotation;
            return moved < StillMps * Time.deltaTime && turned < StillDps * Time.deltaTime;
        }

        async Task Upload(Color32[] pixels, int w, int h, bool flip, int quality, string meta)
        {
            try
            {
                if (flip) FlipRows(pixels, w, h);
                var jpg = ImageConversion.EncodeArrayToJPG(pixels, GraphicsFormat.R8G8B8A8_SRGB, (uint)w, (uint)h, 0, quality);
                using var req = new HttpRequestMessage(HttpMethod.Post, _url) { Content = new ByteArrayContent(jpg) };
                req.Content.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
                req.Headers.TryAddWithoutValidation("X-Frame", meta);
                using var res = await Http.SendAsync(req);
                if (res.IsSuccessStatusCode) _lastError = "";
                else _lastError = Short($"{(int)res.StatusCode} {await res.Content.ReadAsStringAsync()}");
            }
            catch (Exception e) { _lastError = Short(e.Message); }
            finally { _uploading = false; }
        }

        static string Short(string s) => s.Length > 60 ? s.Substring(0, 60) : s;

        static void FlipRows(Color32[] px, int w, int h)
        {
            var row = new Color32[w];
            for (int top = 0, bottom = h - 1; top < bottom; top++, bottom--)
            {
                Array.Copy(px, top * w, row, 0, w);
                Array.Copy(px, bottom * w, px, top * w, w);
                Array.Copy(row, 0, px, bottom * w, w);
            }
        }
    }
}
