using System.Collections.Generic;
using System.Text;
using UnityEngine;

namespace EagleEye
{
    /// What the guide card shows. The PC sends it (pc/eagleeye/guide.py); Hud makes the ones for steps 1 and 2.
    public class Guide
    {
        public class Row { public string name = "", state = "todo", text = ""; public float p; }

        public int step = 1, of = 5;
        public bool done;
        public string title = "", say = "", foot = "";
        public readonly List<Row> rows = new List<Row>();
    }

    /// A card in front of `parent`: a mark per step, one large instruction, a row with a bar per camera, small print.
    public class GuideCard
    {
        const float W = 0.62f, Pad = 0.022f, RowH = 0.042f, BarX = 0.205f, BarW = 0.14f;
        static readonly Color Grey = new Color(0.72f, 0.72f, 0.72f), Dim = new Color(0.32f, 0.32f, 0.32f);

        class RowView { public TextMesh name, text; public Transform track, bar; }

        readonly Transform _root, _back;
        readonly TextMesh _head, _say, _foot;
        readonly List<Transform> _marks = new List<Transform>();
        readonly List<RowView> _rows = new List<RowView>();

        public GuideCard(Transform parent, Vector3 top)
        {
            _root = new GameObject("Guide").transform;
            _root.SetParent(parent, false);
            _root.localPosition = top;
            _back = Looks.Quad(_root, new Color(0f, 0f, 0f, 0.82f), 0);
            _head = Looks.Text(_root, 0.022f, Looks.Blue);
            _say = Looks.Text(_root, 0.042f, Color.white);
            _foot = Looks.Text(_root, 0.02f, Grey);
            Show(null);
        }

        public void Show(Guide g)
        {
            _root.gameObject.SetActive(g != null);
            if (g == null) return;
            float left = -W / 2f + Pad, y = -Pad, inner = W - 2f * Pad;

            for (int i = 0; i < g.of; i++)
            {
                if (i == _marks.Count) _marks.Add(Looks.Quad(_root, Dim, 1));
                float w = inner / g.of;
                Looks.Place(_marks[i], left + i * w, y, w - 0.008f, 0.008f);
                Looks.Paint(_marks[i], i + 1 < g.step || g.done ? Looks.Green : i + 1 == g.step ? Looks.Blue : Dim);
            }
            y -= 0.022f;
            y = Put(_head, $"STEP {g.step} OF {g.of}   {g.title}", 50, left, y) - 0.008f;
            y = Put(_say, g.say, 30, left, y) - 0.014f;

            for (int i = 0; i < g.rows.Count; i++)
            {
                if (i == _rows.Count)
                    _rows.Add(new RowView
                    {
                        name = Looks.Text(_root, 0.025f, Color.white), text = Looks.Text(_root, 0.025f, Color.white),
                        track = Looks.Quad(_root, Dim, 1), bar = Looks.Quad(_root, Dim, 2)
                    });
                var (r, v) = (g.rows[i], _rows[i]);
                var color = r.state == "ok" ? Looks.Green : r.state == "bad" ? Looks.Red : Looks.Amber;
                Put(v.name, r.name.Length > 16 ? r.name.Substring(0, 15) + "." : r.name, 99, left, y);
                Put(v.text, r.text, 99, left + BarX + BarW + 0.018f, y);
                v.text.color = color;
                Looks.Place(v.track, left + BarX, y - 0.009f, BarW, 0.014f);
                Looks.Place(v.bar, left + BarX, y - 0.009f, BarW * Mathf.Clamp01(r.p), 0.014f);
                Looks.Paint(v.bar, color);
                y -= RowH;
            }
            for (int i = 0; i < _rows.Count; i++)
                foreach (var c in new Component[] { _rows[i].name, _rows[i].text, _rows[i].track, _rows[i].bar })
                    c.gameObject.SetActive(i < g.rows.Count);

            _foot.gameObject.SetActive(g.foot != "");
            if (g.foot != "") y = Put(_foot, g.foot, 56, left, y - 0.004f);
            Looks.Place(_back, -W / 2f, 0f, W, -y + Pad);
        }

        /// Shows the text with its top left corner at x, y and returns where it ends.
        static float Put(TextMesh t, string text, int max, float x, float y)
        {
            t.text = Wrap(text, max);
            t.transform.localPosition = new Vector3(x, y, 0f);
            return y - t.GetComponent<MeshRenderer>().localBounds.size.y * t.transform.localScale.y;
        }

        /// Breaks each line at spaces so no line is longer than max characters (a single longer word stays whole).
        public static string Wrap(string text, int max)
        {
            var sb = new StringBuilder();
            foreach (var line in text.Split('\n'))
            {
                var len = 0;
                foreach (var word in line.Split(' '))
                {
                    if (len > 0 && len + 1 + word.Length > max) { sb.Append('\n'); len = 0; }
                    else if (len > 0) { sb.Append(' '); len++; }
                    sb.Append(word); len += word.Length;
                }
                sb.Append('\n');
            }
            return sb.ToString().TrimEnd('\n');
        }
    }

    /// Unlit shapes and text. The scene has no light, and Sprites/Default is always part of a build.
    public static class Looks
    {
        public static readonly Color Green = new Color(0.35f, 0.95f, 0.45f), Amber = new Color(1f, 0.75f, 0.2f),
            Red = new Color(1f, 0.4f, 0.35f), Blue = new Color(0.4f, 0.75f, 1f);

        public static Material Flat(Color color, int layer = 0) =>
            new Material(Shader.Find("Sprites/Default")) { color = color, renderQueue = 2990 + layer }; // text is at 3000

        public static Transform Shape(PrimitiveType type, Transform parent, Material material)
        {
            var g = GameObject.CreatePrimitive(type);
            var c = g.GetComponent<Collider>();
            if (Application.isPlaying) Object.Destroy(c); else Object.DestroyImmediate(c);
            g.GetComponent<Renderer>().sharedMaterial = material;
            g.transform.SetParent(parent, false);
            return g.transform;
        }

        public static Transform Quad(Transform parent, Color color, int layer) => Shape(PrimitiveType.Quad, parent, Flat(color, layer));

        /// The quad's top left corner and size, in its parent's plane.
        public static void Place(Transform quad, float x, float y, float w, float h)
        {
            quad.localPosition = new Vector3(x + w / 2f, y - h / 2f, 0f);
            quad.localScale = new Vector3(w, h, 1f);
        }

        public static void Paint(Transform shape, Color color) => shape.GetComponent<Renderer>().sharedMaterial.color = color;

        /// Text whose lines are `height` metres apart, with its top left corner at its position.
        public static TextMesh Text(Transform parent, float height, Color color)
        {
            var t = new GameObject("Text").AddComponent<TextMesh>();
            t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            t.GetComponent<MeshRenderer>().sharedMaterial = t.font.material;
            t.fontSize = 80; t.characterSize = 0.1f; t.anchor = TextAnchor.UpperLeft; t.color = color;
            t.transform.localScale = Vector3.one * (height / 0.92f);
            t.transform.SetParent(parent, false);
            return t;
        }
    }
}
