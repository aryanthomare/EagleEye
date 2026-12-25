using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace EagleEye
{
    /// UDP JSON link to the PC. Sends head pose (anchor-local, Unity coords) at 30 Hz while the
    /// anchor is localized; A = touch/floor, B = touch/truth at the right controller tip.
    public class HeadsetLink : MonoBehaviour
    {
        [SerializeField] public string pcIp = "192.168.1.10";
        [SerializeField] int pcPort = 9001;
        [SerializeField] int listenPort = 9002;
        [SerializeField] float sendHz = 30f;
        [SerializeField] OVRCameraRig rig;
        [SerializeField] AnchorManager anchors;

        public const float TipOffset = 0.05f; // tip sphere 5 cm in front of the right controller
        public event Action<JObject> OnMessage;
        public int Captured { get; private set; }
        /// The PC says a room scan is running (last status message, and it is fresh).
        public bool ScanOn => _scan && Time.time - _scanAt < 3f;
        /// The PC wants one photo, to check where the headset really is.
        public bool PhotoWanted => _photo && Time.time - _scanAt < 3f;

        UdpClient _udp;
        IPEndPoint _pc;
        Thread _rx;
        volatile bool _running;
        readonly ConcurrentQueue<string> _inbox = new ConcurrentQueue<string>();
        float _nextSend, _buzzUntil, _scanAt = -10f;
        bool _aWas, _bWas, _scan, _photo;
        Transform _tip;

        public Vector3 TipWorld => _tip.position;

        void Start()
        {
            _pc = new IPEndPoint(IPAddress.Parse(pcIp), pcPort);
            _udp = new UdpClient(listenPort);
            _running = true;
            _rx = new Thread(Receive) { IsBackground = true };
            _rx.Start();

            var s = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            Destroy(s.GetComponent<Collider>());
            s.name = "ControllerTip";
            s.transform.SetParent(rig.rightControllerAnchor, false);
            s.transform.localPosition = Vector3.forward * TipOffset;
            s.transform.localScale = Vector3.one * 0.01f;
            s.GetComponent<Renderer>().material.color = Color.yellow;
            _tip = s.transform;
        }

        void Receive()
        {
            var any = new IPEndPoint(IPAddress.Any, 0);
            while (_running)
            {
                try { _inbox.Enqueue(Encoding.UTF8.GetString(_udp.Receive(ref any))); }
                catch (SocketException) { }
                catch (ObjectDisposedException) { return; }
            }
        }

        void Update()
        {
            while (_inbox.TryDequeue(out var raw))
            {
                JObject msg;
                try { msg = JObject.Parse(raw); } catch { continue; }
                if ((string)msg["type"] == "captured")
                {
                    Captured = (int?)msg["n"] ?? Captured;
                    Buzz(0.1f);
                }
                if ((string)msg["type"] == "status")
                {
                    _scan = (bool?)msg["scan"] ?? false;
                    _photo = (bool?)msg["photo"] ?? false;
                    _scanAt = Time.time;
                }
                OnMessage?.Invoke(msg);
            }
            if (_buzzUntil > 0 && Time.time > _buzzUntil)
            {
                OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.RTouch);
                _buzzUntil = 0;
            }

            if (!anchors.IsLocalized)
            {
                if (Time.time < _nextSend) return;
                _nextSend = Time.time + 1f;
                SendJson("{\"type\":\"hello\"}"); // no poses yet: lets the PC answer all the same
                return;
            }
            var a = anchors.Anchor;
            if (Time.time >= _nextSend)
            {
                _nextSend = Time.time + 1f / sendHz;
                var head = rig.centerEyeAnchor;
                var p = a.InverseTransformPoint(head.position);
                var q = Quaternion.Inverse(a.rotation) * head.rotation;
                SendJson("{\"type\":\"pose\",\"pos\":" + V(p) + ",\"rot\":[" + F(q.x) + "," + F(q.y) + "," + F(q.z) + "," + F(q.w) + "]}");
            }
            bool aNow = Buttons.A, bNow = Buttons.B;
            if (aNow && !_aWas) SendTouch("floor", a);
            if (bNow && !_bWas) SendTouch("truth", a);
            _aWas = aNow; _bWas = bNow;
        }

        public void Buzz(float seconds)
        {
            OVRInput.SetControllerVibration(1f, 0.6f, OVRInput.Controller.RTouch);
            _buzzUntil = Time.time + seconds;
        }

        void SendTouch(string kind, Transform a) =>
            SendJson("{\"type\":\"touch\",\"kind\":\"" + kind + "\",\"pos\":" + V(a.InverseTransformPoint(_tip.position)) + "}");

        public void SendJson(string json)
        {
            var b = Encoding.UTF8.GetBytes(json);
            try { _udp.Send(b, b.Length, _pc); } catch (SocketException) { }
        }

        internal static string F(float f) => f.ToString("R", CultureInfo.InvariantCulture);
        internal static string V(Vector3 v) => "[" + F(v.x) + "," + F(v.y) + "," + F(v.z) + "]";

        void OnDestroy()
        {
            _running = false;
            _udp?.Close();
        }
    }
}
