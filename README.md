# LWIR Stereo in Logistics: Measuring the Goods That Visible Stereo Sees Through

**WACV 2027 (Applications Track)**

Kanoto Ishikawa<sup>1</sup>, Shiori Kuno<sup>2</sup>, Kazuma Kitazawa<sup>1</sup>, Ayaka Hanyu<sup>2</sup>, Hiroki Soda<sup>2</sup>, Tsuyoshi Takatani<sup>1</sup>

<sup>1</sup>University of Tsukuba&emsp;<sup>2</sup>Toyota Industries Corporation

---

> **Status:** The code and dataset are being prepared and will be released in this repository before WACV 2027 (January 4–8, 2027). Links to the paper, project page, and dataset will be added here as they become available.

## Abstract

Transparent, film-wrapped, and dark goods are common in logistics, yet they defeat both visible stereo and structured-light scanning, which depend on the surface reflectance these materials lack. We measure them in the long-wave infrared (LWIR), where an object is imaged by its own thermal emission and its visible-light behavior becomes irrelevant. As no stereo foundation model exists for thermal images, we keep a visible one frozen and close the domain gap with an LWIR front end of inter-camera sensitivity correction, stripe-noise removal, and tone mapping. Scoring depth on the object region alone, as a picking system does, we measure 14 photometrically challenging goods against calibrated ground truth to 18.1 mm RMSE at a 1.6 m working distance, over 37 scenes on the floor, inside a logistics container, and piled in it. Our central result is a material effect rather than an overall accuracy claim: the two modalities fail on disjoint materials. Visible stereo degrades on exactly the goods a scanner cannot measure without a matte coating, and places them *behind* their true surface, where a gripper trusting that depth closes beyond the object. Ours is unmoved by the material.

## Links

- Paper: coming soon
- Project page: coming soon
- Dataset: coming soon

## Citation

```bibtex
@inproceedings{ishikawa2027lwirstereo,
  title     = {{LWIR} Stereo in Logistics: Measuring the Goods That Visible Stereo Sees Through},
  author    = {Ishikawa, Kanoto and Kuno, Shiori and Kitazawa, Kazuma and Hanyu, Ayaka and Soda, Hiroki and Takatani, Tsuyoshi},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
