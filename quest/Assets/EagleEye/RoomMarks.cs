using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.Rendering;

namespace EagleEye
{
    /// What a room scan has so far, drawn in the room: dots on the surfaces it knows, a ball at each touched lens and a
    /// small pyramid at each camera whose place is known. All positions are in the anchor's frame.
    public class RoomMarks
    {
        const float DotR = 0.007f, BallD = 0.03f, Edge = 0.004f, DotsKeepS = 3f;
        static readonly Vector3[] Corners = { Vector3.right, Vector3.left, Vector3.up, Vector3.down, Vector3.forward, Vector3.back };
        static readonly int[] Faces = { 0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5 };

        public readonly Transform Root = new GameObject("RoomMarks").transform;
        readonly List<Transform> _balls = new List<Transform>(), _lines = new List<Transform>();
        readonly Material _green = Looks.Flat(Looks.Green);
        readonly GameObject _dots = new GameObject("Dots");
        readonly Mesh _mesh = new Mesh { indexFormat = IndexFormat.UInt32 };
        readonly SortedDictionary<int, Vector3> _at = new SortedDictionary<int, Vector3>();
        string _scan = "";
        bool _changed;
        float _dotsT = -10f, _drawnT = -10f;

        public RoomMarks()
        {
            _dots.transform.SetParent(Root, false);
            _dots.AddComponent<MeshFilter>().sharedMesh = _mesh;
            _dots.AddComponent<MeshRenderer>().sharedMaterial = Looks.Flat(new Color(0.4f, 0.8f, 1f, 0.85f));
            _mesh.MarkDynamic();
        }

        /// guide: the PC's guide card; null: nothing to show.
        public void Show(JObject guide)
        {
            var balls = guide?["balls"] as JArray ?? new JArray();
            for (int i = 0; i < balls.Count; i++)
            {
                if (i == _balls.Count)
                {
                    _balls.Add(Looks.Shape(PrimitiveType.Sphere, Root, _green));
                    _balls[i].localScale = Vector3.one * BallD;
                }
                _balls[i].localPosition = P(balls[i]);
            }
            Only(_balls, balls.Count);

            int n = 0;
            foreach (var c in guide?["cams"] as JArray ?? new JArray())
                for (int i = 0; i < 4; i++) // c: the camera, then the four corners of its view
                {
                    Line(n++, P(c[0]), P(c[1 + i]));
                    Line(n++, P(c[1 + i]), P(c[1 + (i + 1) % 4]));
                }
            Only(_lines, n);
        }

        /// One packet of dots; they come again and again, so a lost one is filled in later.
        public void Dots(JObject msg, float now)
        {
            var scan = (string)msg["id"];
            if (scan != _scan) { _scan = scan; _at.Clear(); }
            _dotsT = now;
            var p = (JArray)msg["p"];
            int at = (int)msg["at"], had = _at.Count;
            for (int i = 0; i + 2 < p.Count; i += 3)
                _at[at + i / 3] = new Vector3((int)p[i], (int)p[i + 1], (int)p[i + 2]) / 100f;
            _changed |= _at.Count != had;
        }

        public void Update(float now)
        {
            _dots.SetActive(now - _dotsT < DotsKeepS);
            if (!_changed || now - _drawnT < 0.5f) return;
            _changed = false;
            _drawnT = now;
            var v = new List<Vector3>(6 * _at.Count);
            var t = new List<int>(24 * _at.Count);
            foreach (var p in _at.Values)
            {
                foreach (var f in Faces) t.Add(v.Count + f);
                foreach (var c in Corners) v.Add(p + DotR * c);
            }
            _mesh.Clear();
            _mesh.SetVertices(v);
            _mesh.SetColors(v.ConvertAll(_ => Color.white));
            _mesh.SetTriangles(t, 0);
        }

        void Line(int i, Vector3 a, Vector3 b)
        {
            if (i == _lines.Count) _lines.Add(Looks.Shape(PrimitiveType.Cube, Root, _green));
            _lines[i].localPosition = (a + b) / 2f;
            _lines[i].localRotation = a == b ? Quaternion.identity : Quaternion.LookRotation(b - a);
            _lines[i].localScale = new Vector3(Edge, Edge, (b - a).magnitude);
        }

        static void Only(List<Transform> pool, int n)
        {
            for (int i = 0; i < pool.Count; i++) pool[i].gameObject.SetActive(i < n);
        }

        static Vector3 P(JToken p) => new Vector3((float)p[0], (float)p[1], (float)p[2]);
    }
}
