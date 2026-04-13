// Copyright (c) 2023 homuler
//
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file or at
// https://opensource.org/licenses/MIT.

using System.Collections;
using System.Collections.Generic;
using Mediapipe.Tasks.Vision.HandLandmarker;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;

namespace Mediapipe.Unity.Sample.HandLandmarkDetection
{
  public class HandLandmarkerRunner : VisionTaskApiRunner<HandLandmarker>
  {
    [SerializeField] private HandLandmarkerResultAnnotationController _handLandmarkerResultAnnotationController;

    private Experimental.TextureFramePool _textureFramePool;

    public readonly HandLandmarkDetectionConfig config = new HandLandmarkDetectionConfig();

    private struct FingerState
    {
      public bool Thumb, Index, Middle, Ring, Pinky;

      public override string ToString() => $"Thumb:{Thumb} Index:{Index} Middle:{Middle} Ring:{Ring} Pinky:{Pinky}";
    }

    private List<FingerState> previousStates = new List<FingerState>();

    private FingerState targetPose = new FingerState { Index = true, Middle = true };

    private List<bool> previousMatches = new List<bool>();

    private List<FingerState> predefinedPoses = new List<FingerState>
    {
      new FingerState { Thumb = false, Index = false, Middle = false, Ring = false, Pinky = false }, // Fist
      new FingerState { Thumb = true, Index = true, Middle = true, Ring = true, Pinky = true }, // Open hand
      new FingerState { Thumb = false, Index = true, Middle = true, Ring = false, Pinky = false }, // Peace
      new FingerState { Thumb = true, Index = false, Middle = false, Ring = false, Pinky = false }  // Thumb up
    };

    private System.Random poseRandom = new System.Random();

    public UnityEngine.UI.Image poseImage;

    public List<Sprite> poseSprites = new List<Sprite>();

    public Transform[] fingerBones = new Transform[5]; // Thumb, Index, Middle, Ring, Pinky

    public Transform[] xrFingerJoints = new Transform[5]; // XR Hand joints: Thumb, Index, Middle, Ring, Pinky

    public override void Stop()
    {
      base.Stop();
      _textureFramePool?.Dispose();
      _textureFramePool = null;
    }

    protected override IEnumerator Run()
    {
      Debug.Log($"Delegate = {config.Delegate}");
      Debug.Log($"Image Read Mode = {config.ImageReadMode}");
      Debug.Log($"Running Mode = {config.RunningMode}");
      Debug.Log($"NumHands = {config.NumHands}");
      Debug.Log($"MinHandDetectionConfidence = {config.MinHandDetectionConfidence}");
      Debug.Log($"MinHandPresenceConfidence = {config.MinHandPresenceConfidence}");
      Debug.Log($"MinTrackingConfidence = {config.MinTrackingConfidence}");

      config.NumHands = 2;

      GenerateRandomPose();

      yield return AssetLoader.PrepareAssetAsync(config.ModelPath);

      var options = config.GetHandLandmarkerOptions(config.RunningMode == Tasks.Vision.Core.RunningMode.LIVE_STREAM ? OnHandLandmarkDetectionOutput : null);
      taskApi = HandLandmarker.CreateFromOptions(options, GpuManager.GpuResources);
      var imageSource = ImageSourceProvider.ImageSource;

      yield return imageSource.Play();

      if (!imageSource.isPrepared)
      {
        Debug.LogError("Failed to start ImageSource, exiting...");
        yield break;
      }

      // Use RGBA32 as the input format.
      // TODO: When using GpuBuffer, MediaPipe assumes that the input format is BGRA, so maybe the following code needs to be fixed.
      _textureFramePool = new Experimental.TextureFramePool(imageSource.textureWidth, imageSource.textureHeight, TextureFormat.RGBA32, 10);

      // NOTE: The screen will be resized later, keeping the aspect ratio.
      screen.Initialize(imageSource);

      SetupAnnotationController(_handLandmarkerResultAnnotationController, imageSource);

      var transformationOptions = imageSource.GetTransformationOptions();
      var flipHorizontally = transformationOptions.flipHorizontally;
      var flipVertically = transformationOptions.flipVertically;
      var imageProcessingOptions = new Tasks.Vision.Core.ImageProcessingOptions(rotationDegrees: (int)transformationOptions.rotationAngle);

      AsyncGPUReadbackRequest req = default;
      var waitUntilReqDone = new WaitUntil(() => req.done);
      var waitForEndOfFrame = new WaitForEndOfFrame();
      var result = HandLandmarkerResult.Alloc(options.numHands);

      // NOTE: we can share the GL context of the render thread with MediaPipe (for now, only on Android)
      var canUseGpuImage = SystemInfo.graphicsDeviceType == GraphicsDeviceType.OpenGLES3 && GpuManager.GpuResources != null;
      using var glContext = canUseGpuImage ? GpuManager.GetGlContext() : null;

      while (true)
      {
        if (isPaused)
        {
          yield return new WaitWhile(() => isPaused);
        }

        if (!_textureFramePool.TryGetTextureFrame(out var textureFrame))
        {
          yield return new WaitForEndOfFrame();
          continue;
        }

        // Build the input Image
        Image image;
        switch (config.ImageReadMode)
        {
          case ImageReadMode.GPU:
            if (!canUseGpuImage)
            {
              throw new System.Exception("ImageReadMode.GPU is not supported");
            }
            textureFrame.ReadTextureOnGPU(imageSource.GetCurrentTexture(), flipHorizontally, flipVertically);
            image = textureFrame.BuildGPUImage(glContext);
            // TODO: Currently we wait here for one frame to make sure the texture is fully copied to the TextureFrame before sending it to MediaPipe.
            // This usually works but is not guaranteed. Find a proper way to do this. See: https://github.com/homuler/MediaPipeUnityPlugin/pull/1311
            yield return waitForEndOfFrame;
            break;
          case ImageReadMode.CPU:
            yield return waitForEndOfFrame;
            textureFrame.ReadTextureOnCPU(imageSource.GetCurrentTexture(), flipHorizontally, flipVertically);
            image = textureFrame.BuildCPUImage();
            textureFrame.Release();
            break;
          case ImageReadMode.CPUAsync:
          default:
            req = textureFrame.ReadTextureAsync(imageSource.GetCurrentTexture(), flipHorizontally, flipVertically);
            yield return waitUntilReqDone;

            if (req.hasError)
            {
              Debug.LogWarning($"Failed to read texture from the image source");
              continue;
            }
            image = textureFrame.BuildCPUImage();
            textureFrame.Release();
            break;
        }

        switch (taskApi.runningMode)
        {
          case Tasks.Vision.Core.RunningMode.IMAGE:
            if (taskApi.TryDetect(image, imageProcessingOptions, ref result))
            {
              _handLandmarkerResultAnnotationController.DrawNow(result);
            }
            else
            {
              _handLandmarkerResultAnnotationController.DrawNow(default);
            }
            break;
          case Tasks.Vision.Core.RunningMode.VIDEO:
            if (taskApi.TryDetectForVideo(image, GetCurrentTimestampMillisec(), imageProcessingOptions, ref result))
            {
              _handLandmarkerResultAnnotationController.DrawNow(result);
            }
            else
            {
              _handLandmarkerResultAnnotationController.DrawNow(default);
            }
            break;
          case Tasks.Vision.Core.RunningMode.LIVE_STREAM:
            taskApi.DetectAsync(image, GetCurrentTimestampMillisec(), imageProcessingOptions);
            break;
        }
      }
    }

    private bool IsFingerOpen(int tipIndex, int jointIndex, Mediapipe.Tasks.Components.Containers.NormalizedLandmarks hand)
    {
      var tip = hand.landmarks[tipIndex];
      var joint = hand.landmarks[jointIndex];
      return tip.y < joint.y;
    }

    private bool IsThumbOpen(Mediapipe.Tasks.Components.Containers.NormalizedLandmarks hand)
    {
      var wrist = hand.landmarks[0];
      var tip = hand.landmarks[4];
      var joint = hand.landmarks[3];

      bool isRightHand = tip.x > wrist.x;

      if (isRightHand)
      {
        return tip.x < joint.x;
      }
      else
      {
        return tip.x < joint.x;
      }
    }

    private FingerState DetectFingers(Mediapipe.Tasks.Components.Containers.NormalizedLandmarks hand)
    {
      FingerState state;
      state.Thumb = IsThumbOpen(hand);
      state.Index = IsFingerOpen(8, 6, hand);
      state.Middle = IsFingerOpen(12, 10, hand);
      state.Ring = IsFingerOpen(16, 14, hand);
      state.Pinky = IsFingerOpen(20, 18, hand);
      return state;
    }

    private bool IsPoseMatch(FingerState current, FingerState target)
    {
      return current.Thumb == target.Thumb &&
             current.Index == target.Index &&
             current.Middle == target.Middle &&
             current.Ring == target.Ring &&
             current.Pinky == target.Pinky;
    }

    private void GenerateRandomPose()
    {
      int randomIndex = poseRandom.Next(predefinedPoses.Count);
      targetPose = predefinedPoses[randomIndex];
      Debug.Log($"New Target Pose: {targetPose}");

      ApplyPose(targetPose);
      ApplyPoseToXRHand(targetPose);

      if (poseImage != null && randomIndex < poseSprites.Count)
      {
        poseImage.sprite = poseSprites[randomIndex];
      }
    }

    private void ApplyPose(FingerState pose)
    {
      if (fingerBones == null || fingerBones.Length == 0)
        return;

      // Finger order: Thumb(0), Index(1), Middle(2), Ring(3), Pinky(4)
      bool[] fingerStates = { pose.Thumb, pose.Index, pose.Middle, pose.Ring, pose.Pinky };

      for (int i = 0; i < fingerBones.Length && i < fingerStates.Length; i++)
      {
        if (fingerBones[i] == null)
          continue;

        // OPEN: rotate to straight (0 rotation on X axis)
        // CLOSED: rotate to bent (45 degrees on X axis)
        Quaternion targetRotation = fingerStates[i] 
          ? Quaternion.Euler(0, 0, 0)      // Open - straight
          : Quaternion.Euler(45, 0, 0);    // Closed - bent

        fingerBones[i].localRotation = targetRotation;
      }
    }

    private void ApplyPoseToXRHand(FingerState pose)
    {
      if (xrFingerJoints == null || xrFingerJoints.Length == 0)
        return;

      // Finger order: Thumb(0), Index(1), Middle(2), Ring(3), Pinky(4)
      bool[] fingerStates = { pose.Thumb, pose.Index, pose.Middle, pose.Ring, pose.Pinky };

      for (int i = 0; i < xrFingerJoints.Length && i < fingerStates.Length; i++)
      {
        if (xrFingerJoints[i] == null)
          continue;

        // OPEN: rotate to extended (0 rotation)
        // CLOSED: rotate to flexed (70 degrees on X axis)
        Quaternion targetRotation = fingerStates[i]
          ? Quaternion.Euler(0, 0, 0)       // Open - extended
          : Quaternion.Euler(70, 0, 0);     // Closed - flexed

        xrFingerJoints[i].localRotation = targetRotation;
      }
    }

    private void OnHandLandmarkDetectionOutput(HandLandmarkerResult result, Image image, long timestamp)
    {
      _handLandmarkerResultAnnotationController.DrawLater(result);

      if (result.handLandmarks != null)
      {
        // Adjust the list sizes to match the number of detected hands
        while (previousStates.Count < result.handLandmarks.Count)
        {
          previousStates.Add(new FingerState());
        }
        while (previousStates.Count > result.handLandmarks.Count)
        {
          previousStates.RemoveAt(previousStates.Count - 1);
        }
        while (previousMatches.Count < result.handLandmarks.Count)
        {
          previousMatches.Add(false);
        }
        while (previousMatches.Count > result.handLandmarks.Count)
        {
          previousMatches.RemoveAt(previousMatches.Count - 1);
        }

        for (int i = 0; i < result.handLandmarks.Count; i++)
        {
          var hand = result.handLandmarks[i];
          var state = DetectFingers(hand);
          if (state.Thumb != previousStates[i].Thumb ||
              state.Index != previousStates[i].Index ||
              state.Middle != previousStates[i].Middle ||
              state.Ring != previousStates[i].Ring ||
              state.Pinky != previousStates[i].Pinky)
          {
            Debug.Log($"Hand {i} → {state}");
            previousStates[i] = state;
          }

          // Check pose match
          bool isMatch = IsPoseMatch(state, targetPose);
          if (isMatch != previousMatches[i])
          {
            if (isMatch)
            {
              Debug.Log("✅ Pose Matched");
              GenerateRandomPose();
            }
            else
              Debug.Log("❌ Try Again");
            previousMatches[i] = isMatch;
          }
        }
      }
    }
  }
}
