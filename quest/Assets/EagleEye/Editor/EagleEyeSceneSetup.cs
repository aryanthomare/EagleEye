using System.Linq;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using UnityEditor;
using UnityEditor.SceneManagement;
using Meta.XR;
using UnityEngine;

namespace EagleEye.EditorTools
{
    /// EagleEye → Set Up Scene: builds the whole v1 scene (rig + passthrough + wired EagleEye object),
    /// sets the Meta project features it needs, and saves it as the only build scene.
    public static class EagleEyeSceneSetup
    {
        const string RigPrefab = "Packages/com.meta.xr.sdk.core/Prefabs/OVRCameraRig.prefab";
        const string ScenePath = "Assets/Scenes/EagleEye.unity";

        [MenuItem("EagleEye/Set Up Scene")]
        static void SetUp()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(RigPrefab);
            if (prefab == null) { Debug.LogError($"EagleEye: {RigPrefab} not found — is Meta XR Core SDK installed?"); return; }
            var rigGo = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            var rig = rigGo.GetComponent<OVRCameraRig>();

            var manager = rigGo.GetComponent<OVRManager>();
            if (!manager) manager = rigGo.AddComponent<OVRManager>(); // Unity fake-null: no ?? here
            manager.trackingOriginType = OVRManager.TrackingOrigin.FloorLevel;
            manager.isInsightPassthroughEnabled = true;
            rigGo.AddComponent<OVRPassthroughLayer>(); // always composited behind the scene (underlay)

            foreach (var cam in rigGo.GetComponentsInChildren<Camera>(true))
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0, 0, 0, 0); // transparent so passthrough shows through
            }

            // Set before the first anchor is saved: saved anchors and PlayerPrefs belong to the app ID.
            PlayerSettings.companyName = "EagleEye";
            PlayerSettings.productName = "EagleEye";
            PlayerSettings.SetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android, "com.eagleeye.quest");
            PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed; // scan frames go to the panel over plain HTTP

            var config = OVRProjectConfig.CachedProjectConfig;
            config.anchorSupport = OVRProjectConfig.AnchorSupport.Enabled;
            config.insightPassthroughSupport = OVRProjectConfig.FeatureSupport.Required;
            config.isPassthroughCameraAccessEnabled = true; // else Meta's manifest tool strips HEADSET_CAMERA
            OVRProjectConfig.CommitProjectConfig(config);

            var ee = new GameObject("EagleEye");
            var anchors = ee.AddComponent<AnchorManager>();
            var link = ee.AddComponent<HeadsetLink>();
            var boxes = ee.AddComponent<BoxRenderer>();
            var hud = ee.AddComponent<Hud>();
            var pca = ee.AddComponent<PassthroughCameraAccess>();
            pca.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            pca.RequestedResolution = new Vector2Int(1280, 960);
            var scan = ee.AddComponent<ScanCapture>();
            Wire(anchors, ("rig", rig));
            Wire(link, ("rig", rig), ("anchors", anchors));
            Wire(boxes, ("link", link), ("anchors", anchors));
            Wire(hud, ("rig", rig), ("link", link), ("anchors", anchors), ("scan", scan));
            Wire(scan, ("rig", rig), ("link", link), ("anchors", anchors), ("cam", pca));
            var ip = LanIPv4();
            if (ip != null) link.pcIp = ip;

            System.IO.Directory.CreateDirectory("Assets/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            Debug.Log($"EagleEye: scene saved to {ScenePath}, pcIp = {link.pcIp}" + (ip == null ? " (LAN IP not detected — set it on HeadsetLink)" : ""));
        }

        static void Wire(Object target, params (string field, Object value)[] refs)
        {
            var so = new SerializedObject(target);
            foreach (var (field, value) in refs)
            {
                var p = so.FindProperty(field);
                if (p == null) { Debug.LogError($"EagleEye: {target.GetType().Name} has no field '{field}'"); continue; }
                p.objectReferenceValue = value;
            }
            so.ApplyModifiedPropertiesWithoutUndo();
        }

        /// IPv4 of the interface that has a default gateway (the real LAN, not WSL/Hyper-V virtual adapters).
        static string LanIPv4() =>
            NetworkInterface.GetAllNetworkInterfaces()
                .Where(n => n.OperationalStatus == OperationalStatus.Up && n.NetworkInterfaceType != NetworkInterfaceType.Loopback)
                .Select(n => n.GetIPProperties())
                .Where(p => p.GatewayAddresses.Any(g => g.Address.AddressFamily == AddressFamily.InterNetwork && !g.Address.Equals(IPAddress.Any)))
                .SelectMany(p => p.UnicastAddresses)
                .Where(a => a.Address.AddressFamily == AddressFamily.InterNetwork)
                .Select(a => a.Address.ToString())
                .FirstOrDefault();
    }
}
