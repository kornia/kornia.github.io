# Image Registration with Kornia and PyTorch in the GPU

> Learn how to align automatically with Kornia Image Registration API.
- **Author:** The Kornia team
- **Published:** 2021-09-09
- **Canonical URL:** https://www.kornia.org/blog/image-registration/
- **Categories:** announcement
- **Status:** Historical archive (2021)

---

Dear kornians,

As previously announced, we are starting to include more high level APIs in [Kornia](https://kornia.readthedocs.io/en/latest/geometry.transform.html) to help developers and researchers create innovative applications for Computer Vision.

![Kornia logo](../images/kornia_logo.png)

The first release in that direction is our [ImageRegistration](https://kornia.readthedocs.io/en/latest/geometry.transform.html#kornia.geometry.transform.image_registrator.ImageRegistrator) API that leverages PyTorch Autograd engine and the GPU power to solve by direct optimization the problem of aligning two images on the fly.

```python
import kornia.geometry as KG

registrator = KG.ImageRegistrator('similarity')
model, interm = registrator.register(img1, img2, output_intermediate_models=True)
```

Image registration is the process of transforming different sets of data into one coordinate system. Data may be multiple photographs, data from different sensors, times, depths, or viewpoints. It is used in computer vision, medical imaging, and compiling and analyzing images and data from satellites. Registration is necessary in order to be able to compare or integrate the data obtained from these different measurements.

![Medical image registration alignment animation](../images/medical_registration.gif)

Learn more @ Papers with Code: [https://paperswithcode.com/task/image-registration](https://paperswithcode.com/task/image-registration)

Finally, in order to create a more advanced application e.g. for computational photography you can refer to our [documentation](https://kornia.readthedocs.io/en/latest/geometry.transform.html) and [runnable tutorial](https://www.kornia.org/tutorials/nbs/image_registration.html).

<div class="blog-video">
  <iframe src="https://www.youtube.com/embed/Re1q6vRfZac" title="Image Registration with Kornia and PyTorch on GPU" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
</div>

Stay tuned for upcoming news and projects around the #kornia universe.

---

Visit our website 🚀 [www.kornia.org](https://www.kornia.org/) 🚀

Give us a star on GitHub: [https://github.com/kornia/kornia](https://github.com/kornia/kornia)

Follow us on X: [https://x.com/kornia_foss](https://x.com/kornia_foss)

Donate (@opencollective) 🙏 [https://opencollective.com/kornia](https://opencollective.com/kornia) 🙏
