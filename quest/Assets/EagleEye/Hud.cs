using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace EagleEye
{
    /// What the wearer reads. During setup the guide card, low in the view, and marks in the room; otherwise the PC
    /// panel's status, one value per line. Above it a large coloured banner when there is news (amber) or a fix (green).
    public class Hud : MonoBehaviour
    {
        [SerializeField] OVRCameraRig rig;
        [SerializeField] HeadsetLink link;
        [SerializeField] AnchorManager anchors;
        [SerializeField] ScanCapture scan;

        const float BannerS = 10f, RepeatS = 60f;  // how long a banner stays, and how long news must be gone to be new again
        static readonly Color Amber = new Color(1f, 0.75f, 0.1f), Green = new Color(0.4f, 1f, 0.5f);

        TextMesh _text, _banner;
        GuideCard _card;
        RoomMarks _marks;
        JObject _guide;  // the PC's, null outside setup
        readonly HashSet<string> _done = new HashSet<string>();  // rows that were done when last shown
        int _step;
        string _stats = "";
        float _lastMsg = -10f, _bannerAt = -100f;
        string _status = "", _note = "";
        readonly Dictionary<string, float> _seen = new Dictionary<string, float>();  // each piece of news, when the PC last said it
        float _statusAt = -10f;

        void Start()
        {
            // at 1 m: status letters about 2.5 cm high, banner letters twice that
            _text = Make("HUD", 48, TextAnchor.UpperCenter, -0.12f);
            _banner = Make("Banner", 96, TextAnchor.LowerCenter, 0.08f);
            _card = new GuideCard(rig.centerEyeAnchor, new Vector3(0f, -0.1f, 1f));
            _marks = new RoomMarks();
            link.OnMessage += OnMessage;
        }

        TextMesh Make(string name, int fontSize, TextAnchor anchor, float y)
        {
            var t = new GameObject(name).AddComponent<TextMesh>();
            t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            t.GetComponent<MeshRenderer>().material = t.font.material;
            t.characterSize = 0.005f; t.fontSize = fontSize; t.anchor = anchor;
            t.transform.SetParent(rig.centerEyeAnchor, false);
            t.transform.localPosition = new Vector3(0f, y, 1f);
            var back = GameObject.CreatePrimitive(PrimitiveType.Quad);
            Destroy(back.GetComponent<Collider>());
            back.GetComponent<Renderer>().material.color = Color.black;
            back.transform.SetParent(t.transform, false);
            return t;
        }

        static void Show(TextMesh t, string text)
        {
            t.gameObject.SetActive(text != "");
            if (text == "") return;
            t.text = text;
            var b = t.GetComponent<MeshRenderer>().localBounds;
            var back = t.transform.GetChild(0);
            back.localPosition = b.center + Vector3.forward * 0.01f;
            back.localScale = new Vector3(b.size.x + 0.04f, b.size.y + 0.03f, 1f);
        }

        static string F(JToken v, string unit) =>
            v == null || v.Type == JTokenType.Null ? "—" : ((float)v).ToString("0.00") + unit;

        void OnMessage(JObject msg)
        {
            var type = (string)msg["type"];
            if (type == "dots") { _marks.Dots(msg, Time.time); return; }
            if (type == "status")
            {
                _guide = msg["guide"] as JObject;
                var note = (string)msg["note"] ?? "";
                _status = (string)msg["text"] ?? "";
                if (note != "") _status = _status.Replace(" | " + note, "");
                _statusAt = Time.time;
                foreach (var n in note.Split(new[] { " | " }, System.StringSplitOptions.RemoveEmptyEntries))
                {
                    var known = _seen.TryGetValue(n, out var at) && Time.time - at < RepeatS;
                    _seen[n] = Time.time;
                    if (known) continue;
                    _note = n;
                    _bannerAt = Time.time;
                    _banner.color = n.Contains("fixed") || n.Contains("corrected") || n.Contains("floor set") ? Green : Amber;
                    link.Buzz(0.3f);
                }
                return;
            }
            if (type != "objects") return;
            _lastMsg = Time.time;
            var st = msg["stats"];
            var count = (msg["objects"] as JArray)?.Count ?? 0;
            _stats = count == 0
                ? "no detection"
                : $"lag {F(st?["latency_s"], " s")}";  // err and jitter are in the status
        }

        void Update()
        {
            var statusOn = Time.time - _statusAt < 3f;  // the panel sends it twice a second
            var guide = Current(statusOn);
            _card.Show(guide);
            Buzz(guide);
            _marks.Show(statusOn && anchors.IsLocalized ? _guide : null);
            _marks.Update(Time.time);
            var a = anchors.Anchor;
            _marks.Root.gameObject.SetActive(a != null);
            if (a != null) _marks.Root.SetPositionAndRotation(a.position, a.rotation);

            var text = _status.Replace(" | ", "\n");
            if (Time.time - _lastMsg <= 1f) text += "\n" + _stats;
            if (Problem != "") text += "\n" + Problem;
            Show(_text, guide == null ? GuideCard.Wrap(text, 40) : "");
            Show(_banner, Time.time - _bannerAt < BannerS ? GuideCard.Wrap(_note, 26) : "");
        }

        string Problem => Buttons.Problem != "" ? Buttons.Problem : scan ? scan.Problem : "scan: not set up (run Set Up Scene)";

        /// The card to show: the first step that is not done. Null outside setup.
        Guide Current(bool pc)
        {
            if (!pc)
                return new Guide { step = 1, title = "CONNECT TO THE PC", say = "Start the panel on the PC", foot = $"looking for it at {link.pcIp}" };
            var g = _guide == null ? null : Parse(_guide);
            if (g != null && g.step == 1) return g;
            if (!anchors.IsLocalized)
            {
                var card = new Guide { step = 2, title = "PLACE THE ROOM ANCHOR", say = "Hold left grip + X for 2 seconds by the door", foot = anchors.Status };
                if (anchors.Saved)  // a new one would undo every camera's calibration, so finding the old one comes first
                {
                    card.title = "FIND THE ROOM ANCHOR";
                    card.say = "Look around by the door. Only if it stays lost, place a new one: every camera then needs a new scan";
                }
                if (Buttons.Problem != "") card.foot = Buttons.Problem + "\n" + card.foot;
                card.rows.Add(new Guide.Row { name = "hold", p = anchors.Hold, text = "left grip + X" });
                return card;
            }
            if (g != null && Problem != "") g.foot = Problem + "\n" + g.foot;
            return g;
        }

        static Guide Parse(JObject o)
        {
            var g = new Guide
            {
                step = (int?)o["step"] ?? 1, of = (int?)o["of"] ?? 5, done = (bool?)o["done"] ?? false,
                title = (string)o["title"] ?? "", say = (string)o["say"] ?? "", foot = (string)o["foot"] ?? ""
            };
            foreach (var r in o["rows"] as JArray ?? new JArray())
                g.rows.Add(new Guide.Row { name = (string)r["name"], state = (string)r["state"], text = (string)r["text"], p = (float)r["p"] });
            return g;
        }

        /// A short buzz when a step or a camera is done, so the wearer notices without reading.
        void Buzz(Guide g)
        {
            var news = g != null && _step > 0 && g.step > _step;
            _step = g?.step ?? 0;
            if (g == null) _done.Clear();
            else
                foreach (var r in g.rows)
                    if (r.state != "ok") _done.Remove(r.name);
                    else if (_done.Add(r.name)) news = true;
            if (news) link.Buzz(0.15f);
        }

        void OnDestroy() { if (link != null) link.OnMessage -= OnMessage; }
    }
}
