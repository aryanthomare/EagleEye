using UnityEngine;
using UnityEngine.XR;

namespace EagleEye
{
    /// Controller buttons read from both Meta's OVRInput and Unity's XR input; under Unity OpenXR
    /// OVRInput can read idle, so either source counts.
    public static class Buttons
    {
        static bool Xr(XRNode node, InputFeatureUsage<bool> usage) =>
            InputDevices.GetDeviceAtXRNode(node).TryGetFeatureValue(usage, out var v) && v;

        static float XrAxis(XRNode node, InputFeatureUsage<float> usage) =>
            InputDevices.GetDeviceAtXRNode(node).TryGetFeatureValue(usage, out var v) ? v : 0f;

        public static float LeftGrip => Mathf.Max(OVRInput.Get(OVRInput.RawAxis1D.LHandTrigger), XrAxis(XRNode.LeftHand, CommonUsages.grip));
        public static bool X => OVRInput.Get(OVRInput.RawButton.X) || Xr(XRNode.LeftHand, CommonUsages.primaryButton);
        public static bool A => OVRInput.Get(OVRInput.RawButton.A) || Xr(XRNode.RightHand, CommonUsages.primaryButton);
        public static bool Y => OVRInput.Get(OVRInput.RawButton.Y) || Xr(XRNode.LeftHand, CommonUsages.secondaryButton);
        public static bool B => OVRInput.Get(OVRInput.RawButton.B) || Xr(XRNode.RightHand, CommonUsages.secondaryButton);

        /// Why presses may not arrive; empty when both controllers are seen.
        public static string Problem =>
            !OVRManager.hasInputFocus ? "buttons are off: close the headset menu"
            : (OVRInput.GetConnectedControllers() & OVRInput.Controller.Touch) != OVRInput.Controller.Touch
                ? "a controller is not seen: pick it up and press a button" : "";
    }
}
