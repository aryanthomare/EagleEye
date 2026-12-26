using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace EagleEye
{
    /// Draws a wireframe box per detected object and the outline of what the camera sees, in the
    /// anchor's frame. Passthrough is an underlay, so both always render over the real world
    /// ("x-ray" through walls). Between messages a box glides on at the speed it came with.
    public class BoxRenderer : MonoBehaviour
    {
        [SerializeField] HeadsetLink link;
        [SerializeField] AnchorManager anchors;
        [SerializeField] Color color = new Color(0.1f, 1f, 0.4f);
        [SerializeField] float edge = 0.015f;
        [SerializeField] Color viewColor = new Color(0.3f, 0.7f, 1f);
        [SerializeField] float viewEdge = 0.006f;

        const float GlideS = 0.5f, EaseS = 0.07f, JumpM = 1f; // moves on this long; 95 % of a correction is done in 3 x EaseS

        class Box
        {
            public Transform root; public Transform[] edges; public TextMesh label;
            public Vector3 goal, vel, offset; // where the last message put it, its speed, and how far off it was shown then
            public float at;

            public void Place()
            {
                var age = Time.time - at;
                root.localPosition = goal + vel * Mathf.Min(age, GlideS) + offset * Mathf.Exp(-age / EaseS);
            }
        }

        readonly Dictionary<string, Box> _boxes = new Dictionary<string, Box>(); // by label: no box slides over to someone else
        readonly List<Transform> _view = new List<Transform>();
        Transform _root;
        float _lastMsg = -10f;

        void Awake()
        {
            _root = new GameObject("Boxes").transform;
            link.OnMessage += OnMessage;
        }

        void OnMessage(JObject msg)
        {
            if ((string)msg["type"] != "objects" || !anchors.IsLocalized) return;
            _lastMsg = Time.time;
            FollowAnchor();
            var objs = msg["objects"] as JArray ?? new JArray();
            var used = new HashSet<string>();
            foreach (var o in objs)
            {
                var label = (string)o["label"];
                var name = label.Replace(" (approx)", "");
                var key = name;
                for (int n = 2; !used.Add(key); n++) key = $"{name}#{n}";
                var size = P(o["size"]);
                var goal = P(o["pos"]) + Vector3.up * size.y / 2f;
                var box = Get(key);
                box.Place();
                var off = box.root.localPosition - goal;
                box.offset = box.root.gameObject.activeSelf && off.magnitude <= JumpM ? off : Vector3.zero;
                box.goal = goal;
                box.vel = o["vel"] is JArray v ? P(v) : Vector3.zero;
                box.at = Time.time;
                box.Place();
                box.root.gameObject.SetActive(true);
                Shape(box, size);
                box.label.text = $"{label} {(float)o["score"]:0.00}";
            }
            foreach (var b in _boxes) if (!used.Contains(b.Key)) b.Value.root.gameObject.SetActive(false);
            ShowView(msg["view"] as JArray ?? new JArray());
        }

        /// pts: the camera, then points around its image border starting at a corner, the same number on each side.
        void ShowView(JArray pts)
        {
            int n = pts.Count - 1, used = 0;
            for (int i = 0; i < n; i++)
            {
                Line(used++, P(pts[1 + i]), P(pts[1 + (i + 1) % n]));
                if (i % (n / 4) == 0) Line(used++, P(pts[0]), P(pts[1 + i]));
            }
            for (int i = used; i < _view.Count; i++) _view[i].gameObject.SetActive(false);
        }

        static Vector3 P(JToken p) => new Vector3((float)p[0], (float)p[1], (float)p[2]);

        void Line(int i, Vector3 a, Vector3 b)
        {
            if (i == _view.Count) _view.Add(Bar(_root, viewColor));
            var t = _view[i];
            t.gameObject.SetActive(a != b);
            if (a == b) return;
            Edge(t, (a + b) / 2f, new Vector3(viewEdge, viewEdge, (b - a).magnitude));
            t.localRotation = Quaternion.LookRotation(b - a);
        }

        static Transform Bar(Transform parent, Color color)
        {
            var c = GameObject.CreatePrimitive(PrimitiveType.Cube);
            Destroy(c.GetComponent<Collider>());
            c.GetComponent<Renderer>().material.color = color;
            c.transform.SetParent(parent, false);
            return c.transform;
        }

        // Copy the anchor pose instead of parenting, so replacing the anchor never destroys the boxes.
        void FollowAnchor()
        {
            var a = anchors.Anchor;
            if (a != null) _root.SetPositionAndRotation(a.position, a.rotation);
        }

        void Update()
        {
            FollowAnchor();
            if (Time.time - _lastMsg > 1f)
            {
                foreach (var b in _boxes.Values) b.root.gameObject.SetActive(false);
                foreach (var v in _view) v.gameObject.SetActive(false);
            }
            foreach (var b in _boxes.Values) b.Place();
            var cam = Camera.main != null ? Camera.main.transform : null;
            if (cam == null) return;
            foreach (var b in _boxes.Values)
                if (b.root.gameObject.activeSelf)
                    b.label.transform.rotation = Quaternion.LookRotation(b.label.transform.position - cam.position);
        }

        Box Get(string key)
        {
            if (_boxes.TryGetValue(key, out var b)) return b;
            b = new Box { root = new GameObject("Box").transform, edges = new Transform[12] };
            b.root.SetParent(_root, false);
            b.root.gameObject.SetActive(false);
            for (int e = 0; e < 12; e++) b.edges[e] = Bar(b.root, color);
            var t = new GameObject("Label").AddComponent<TextMesh>();
            t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            t.GetComponent<MeshRenderer>().material = t.font.material;
            t.characterSize = 0.02f; t.fontSize = 48; t.anchor = TextAnchor.LowerCenter; t.color = color;
            t.transform.SetParent(b.root, false);
            b.label = t;
            return _boxes[key] = b;
        }

        void Shape(Box b, Vector3 s)
        {
            var h = s / 2f;
            int e = 0;
            // 4 edges along each axis
            foreach (var y in new[] { -h.y, h.y }) foreach (var z in new[] { -h.z, h.z })
                Edge(b.edges[e++], new Vector3(0, y, z), new Vector3(s.x, edge, edge));
            foreach (var x in new[] { -h.x, h.x }) foreach (var z in new[] { -h.z, h.z })
                Edge(b.edges[e++], new Vector3(x, 0, z), new Vector3(edge, s.y, edge));
            foreach (var x in new[] { -h.x, h.x }) foreach (var y in new[] { -h.y, h.y })
                Edge(b.edges[e++], new Vector3(x, y, 0), new Vector3(edge, edge, s.z));
            b.label.transform.localPosition = Vector3.up * (h.y + 0.05f);
        }

        static void Edge(Transform t, Vector3 pos, Vector3 scale) { t.localPosition = pos; t.localScale = scale; }

        void OnDestroy() { if (link != null) link.OnMessage -= OnMessage; }
    }
}
