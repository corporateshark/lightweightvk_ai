A collection of samples for the [LightweightVK](https://github.com/corporateshark/lightweightvk) library, vibe-coded with [Claude](https://claude.ai/).

https://github.com/user-attachments/assets/16fa48d6-aac3-484d-b060-54d5430e1863

https://github.com/user-attachments/assets/ff36aaff-cdba-4485-ab07-0b44410c5b08

<img width="1280" height="713" alt="image" src="https://github.com/user-attachments/assets/7e7b0131-71f0-422e-aef0-05cf32f41b23" />
<img width="1280" height="713" alt="image" src="https://github.com/user-attachments/assets/5065bcc7-32d1-4e4f-bfeb-7c95b3beb900" />
<img width="1280" height="713" alt="image" src="https://github.com/user-attachments/assets/574c5db4-186b-4e28-8080-703b08aee132" />
<img width="1280" height="713" alt="image" src="https://github.com/user-attachments/assets/ed2a1198-30f5-4505-a5db-8ff8bcd68c67" />

## References

The `001_GrassField` demo builds on the following papers, talks, articles and projects.

### Trees

- Kuth et al., ["Real-Time GPU Tree Generation"](https://doi.org/10.2312/hpg.20251168), HPG 2025 – the tree generator, the stem tubes, the procedural bark, the Bézier leaves, the seasons, the wind animation and the leaf LOD
- Jason Weber and Joseph Penn, ["Creation and Rendering of Realistic Trees"](https://doi.org/10.1145/218380.218427), SIGGRAPH 1995 – the stem levels, the clones and the trunk lobes
- Charles Loop and Jim Blinn, ["Resolution Independent Curve Rendering using Programmable Graphics Hardware"](https://doi.org/10.1145/1073204.1073303), ACM TOG (SIGGRAPH 2005) – the leaf outlines
- [treegen-native](https://github.com/SamG-Coder/treegen-native) (SamG-Coder) – the branch collars and the healed scars of lost branches
- NVIDIA, ["Into the Woods: Bringing Animated Forests to Real-Time Path Tracing"](https://github.com/NVIDIA-RTX/Whitepapers/tree/main/blogs_demos/forest_blog) – the block culling in the forest compute
- Mattias Widmark, ["Terrain in Battlefield 3: A Modern, Complete and Scalable System"](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/gdc12-terrain-in-battlefield3.pdf), GDC 2012 – the bushes as a sparse, far-reaching decoration level

### Grass

- Klemens Jahrmann and Michael Wimmer, ["Responsive Real-Time Grass Rendering for General 3D Scenes"](https://doi.org/10.1145/3023368.3023380), I3D 2017 – the tufts, the blade orientation, the folded blades, the shape variants and the blade physics
- Eric Wohllaib, ["Procedural Grass in 'Ghost of Tsushima'"](https://gdcvault.com/play/1027214/), GDC 2021 – the distance thinning, the rounded blade normals, the wind texture and the gusts over the fields
- Tiago Sousa, ["Vegetation Procedural Animation and Shading in Crysis"](https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-16-vegetation-procedural-animation-and-shading-crysis), GPU Gems 3, Chapter 16 – the detail flutter

### Terrain and ecosystem

- Guillaume Werle and Benoit Martinez, ["'Ghost Recon Wildlands': Terrain Tools and Technology"](https://gdcvault.com/play/1024029/), GDC 2017 – the terrain pipeline and the fly-by shots
- Etienne Carrier, ["Procedural World Generation of 'Far Cry 5'"](https://gdcvault.com/play/1025557/Procedural-World-Generation-of-Far), GDC 2018 – the terrain pipeline
- Cordonnier et al., ["Large Scale Terrain Generation from Tectonic Uplift and Fluvial Erosion"](https://doi.org/10.1111/cgf.12820), Computer Graphics Forum (Eurographics 2016) – the stream power erosion
- Schott et al., ["Large-scale Terrain Authoring Through Interactive Erosion Simulation"](https://doi.org/10.1145/3592787), ACM TOG 2023 – the uplift and the erosion
- Filip Strugar, ["Continuous Distance-Dependent Level of Detail for Rendering Heightmaps"](https://doi.org/10.1080/2151237X.2009.10129287), Journal of Graphics, GPU, and Game Tools 2009 – the terrain LOD (CDLOD)
- Keith Beven and Michael Kirkby, ["A physically based, variable contributing area model of basin hydrology"](https://doi.org/10.1080/02626667909491834), Hydrological Sciences Bulletin 1979 – the topographic wetness index
- Paul Quinn, Keith Beven, Pierre Chevallier and Olivier Planchon, ["The prediction of hillslope flow paths for distributed hydrological modelling using digital terrain models"](https://doi.org/10.1002/hyp.3360050106), Hydrological Processes 1991 – the multiple-flow-direction accumulation
- Clay John, ["Eroded Terrain Noise"](https://www.shadertoy.com/view/MtGcWh), Shadertoy – the gullies carved into the slopes
- Inigo Quilez, ["Gradient Noise Derivatives"](https://iquilezles.org/articles/gradientnoise/) and ["Value Noise Derivatives"](https://iquilezles.org/articles/morenoise/) – the noise with analytic derivatives and the derivative-damped fBm of the terrain
- Morten S. Mikkelsen, ["Practical Real-Time Hex-Tiling"](https://jcgt.org/published/0011/03/05/), JCGT 2022 – the rock detail on the steep faces

### Atmosphere and sun

- Sébastien Hillaire, ["A Scalable and Production Ready Sky and Atmosphere Rendering Technique"](https://doi.org/10.1111/cgf.14050), Computer Graphics Forum (EGSR 2020) – the atmosphere LUTs and the aerial perspective
- Eric Bruneton and Fabrice Neyret, ["Precomputed Atmospheric Scattering"](https://doi.org/10.1111/j.1467-8659.2008.01245.x), Computer Graphics Forum (EGSR 2008), and Eric Bruneton, ["Precomputed Atmospheric Scattering: a New Implementation"](https://ebruneton.github.io/precomputed_atmospheric_scattering/) (code and article, 2017) – the transmittance LUT parameterization
- Heinz Neckel and Dietrich Labs, ["Solar Limb Darkening 1986–1990 (λλ303 to 1099 nm)"](https://doi.org/10.1007/BF00712494), Solar Physics 1994 – the sun's limb darkening
- Parry Moon and Domina Eberle Spencer, "Illumination from a Non-Uniform Sky", Illuminating Engineering 1942, adopted as the [CIE standard overcast sky](https://cie.co.at/publications/spatial-distribution-daylight-cie-standard-general-sky-0) – the light of the rain's cloud deck

### Clouds

- Andrew Schneider and Nathan Vos, ["The Real-time Volumetric Cloudscapes of Horizon: Zero Dawn"](https://www.guerrilla-games.com/read/the-real-time-volumetric-cloudscapes-of-horizon-zero-dawn), SIGGRAPH 2015 (Advances in Real-Time Rendering in Games) – the cloud density, the Perlin-Worley noise
- Andrew Schneider, ["Nubis, Evolved: Real-Time Volumetric Clouds for Skies, Environments, and VFX"](https://www.guerrilla-games.com/read/nubis-evolved), SIGGRAPH 2022 (Advances in Real-Time Rendering in Games) – the storm clouds
- Sébastien Hillaire, ["Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite"](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/s2016_pbs_frostbite_sky_clouds.pdf), SIGGRAPH 2016 (Physically Based Shading in Theory and Practice) – the cloud density and the energy-conserving integration
- Fabian Bauer, ["Creating the Atmospheric World of Red Dead Redemption 2: A Complete and Integrated Solution"](https://advances.realtimerendering.com/s2019/index.htm), SIGGRAPH 2019 (Advances in Real-Time Rendering in Games) – the cirrus layer
- Bouthors et al., ["Interactive multiple anisotropic scattering in clouds"](https://doi.org/10.1145/1342250.1342277), I3D 2008 – the light diffused through the rain's deck
- Louis G. Henyey and Jesse L. Greenstein, ["Diffuse radiation in the Galaxy"](https://doi.org/10.1086/144246), The Astrophysical Journal 1941 – the clouds' phase function
- World Meteorological Organization, [International Cloud Atlas](https://cloudatlas.wmo.int/) – the nimbostratus deck and its scud
- [cloud-lab](https://github.com/lovisdotio/cloud-lab) (lovisdotio) – ideas for the cloud march

### Weather

- C. Weick and E. Zhou, ["Simulating Tropical Weather in 'Far Cry 6'"](https://www.gdcvault.com/play/1027675/Simulating-Tropical-Weather-in-Far), GDC 2022 – the weather cycle and the haze in the rain
- Sébastien Lagarde, ["Water drop 3b – Physically based wet surfaces"](https://seblagarde.wordpress.com/2013/04/14/water-drop-3b-physically-based-wet-surfaces/), 2013 – the wet materials
- Wang et al., ["Real-Time Rendering of Realistic Rain"](https://www.microsoft.com/en-us/research/publication/real-time-rendering-of-realistic-rain/), Microsoft Research MSR-TR-2006-102, 2006 – rain
- Natalya Tatarchuk, ["Artist-Directable Real-Time Rain Rendering in City Environments"](https://advances.realtimerendering.com/s2006/Chapter3-Artist-Directable_Real-Time_Rain_Rendering_in_City_Environments.pdf), SIGGRAPH 2006 (Advanced Real-Time Rendering in 3D Graphics and Games) – rain
- Niniane Wang and Bretton Wade, ["Rendering Falling Rain and Snow"](https://doi.org/10.1145/1186223.1186241), SIGGRAPH 2004 Sketches – rain
- Pierre Rousseau, Vincent Jolivet and Djamchid Ghazanfarpour, "GPU Rainfall", Journal of Graphics Tools 2008 – rain
- Theodore Kim and Ming C. Lin, ["Physically Based Animation and Rendering of Lightning"](https://gamma.cs.unc.edu/LIGHTNING/), Pacific Graphics 2004 – the lightning bolt and its glow
- Theodore Kim, Jason Sewall, Avneesh Sud and Ming C. Lin, ["Fast Simulation of Laplacian Growth"](https://doi.org/10.1109/MCG.2007.33), IEEE CG&A 2007 – the closed-form potentials of the growing lightning bolt
- Yun et al., ["Physically inspired, interactive lightning generation"](https://doi.org/10.1002/cav.1760), Computer Animation and Virtual Worlds 2017 – the lightning bolt
- Srinivasa G. Narasimhan and Shree K. Nayar, ["Shedding Light on the Weather"](https://doi.org/10.1109/CVPR.2003.1211417), CVPR 2003 – the glow of the lightning bolt in the rain

### Lighting and shading

- Walter et al., ["Microfacet Models for Refraction through Rough Surfaces"](https://doi.org/10.2312/EGWR/EGSR07/195-206), EGSR 2007 – the GGX specular
- Eric Heitz, ["Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs"](https://jcgt.org/published/0003/02/03/), JCGT 2014 – the height-correlated Smith visibility
- Christophe Schlick, ["An Inexpensive BRDF Model for Physically-based Rendering"](https://doi.org/10.1111/1467-8659.1330233), Computer Graphics Forum (Eurographics 1994) – the Fresnel term
- Brian Karis, ["Physically Based Shading on Mobile"](https://www.unrealengine.com/en-US/blog/physically-based-shading-on-mobile), 2014 – the environment BRDF
- Sébastien Lagarde and Charles de Rousiers, ["Moving Frostbite to Physically Based Rendering"](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/course-notes-moving-frostbite-to-pbr-v32.pdf), SIGGRAPH 2014 (Physically Based Shading in Theory and Practice) – the specular occlusion
- Jimenez et al., ["Practical Real-Time Strategies for Accurate Indirect Occlusion"](https://research.activision.com/publications/archives/practical-real-time-strategies-for-accurate-indirect-occlusion), SIGGRAPH 2016 (Physically Based Shading in Theory and Practice) – the multi-bounce ambient occlusion
- Ravi Ramamoorthi and Pat Hanrahan, ["An Efficient Representation for Irradiance Environment Maps"](https://doi.org/10.1145/383259.383317), SIGGRAPH 2001 – the sky light and the sky visibility probes as spherical harmonics
- Gene Greger, Peter Shirley, Philip M. Hubbard and Donald P. Greenberg, ["The Irradiance Volume"](https://doi.org/10.1109/38.656788), IEEE CG&A 1998 – the sky visibility probes in a grid around the camera
- Tae-Yong Kim and Ulrich Neumann, ["Opacity Shadow Maps"](https://doi.org/10.2312/EGWR/EGWR01/177-182), Eurographics Workshop on Rendering 2001 – the crowns' self-shadowing
- Ned Greene, Michael Kass and Gavin Miller, ["Hierarchical Z-Buffer Visibility"](https://doi.org/10.1145/166117.166147), SIGGRAPH 1993 – the Hi-Z occlusion culling
- Randima Fernando, ["Percentage-Closer Soft Shadows"](https://doi.org/10.1145/1187112.1187153), SIGGRAPH 2005 Sketches – the soft shadows and the sunflecks under the crowns
- Morten S. Mikkelsen, ["Bump Mapping Unparametrized Surfaces on the GPU"](https://doi.org/10.1080/2151237X.2010.10390651), Journal of Graphics, GPU, and Game Tools 2010 – the bumps of the rocks

### Vegetation optics

- Masami Monsi and Toshiro Saeki, "Über den Lichtfaktor in den Pflanzengesellschaften und seine Bedeutung für die Stoffproduktion", Japanese Journal of Botany 1953 ([English translation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4246793/)) – the light extinction in the canopy and through the crowns in the sky visibility probes
- Juhan Ross, ["The Radiation Regime and Architecture of Plant Stands"](https://doi.org/10.1007/978-94-009-8647-3), Dr W. Junk Publishers 1981 – the light scattered inside the canopy
- Wout Verhoef, ["Light scattering by leaf layers with application to canopy reflectance modeling: The SAIL model"](https://doi.org/10.1016/0034-4257(84)90057-9), Remote Sensing of Environment 1984 – the light scattered inside the canopy
- Andres Kuusk, "The hot-spot effect of a uniform vegetative cover", Soviet Journal of Remote Sensing 1985 – the grass hotspot
- Stéphane Jacquemoud and Frédéric Baret, ["PROSPECT: A model of leaf optical properties spectra"](https://www.ipgp.fr/~jacquemoud/publications/jacquemoud1990.pdf), Remote Sensing of Environment 1990, and Hosgood et al., ["Leaf Optical Properties EXperiment 93 (LOPEX93)"](https://op.europa.eu/en/publication-detail/-/publication/b1e696da-c757-11e6-a6db-01aa75ed71a1/language-en), EC Joint Research Centre 1994 – the leaf, grass and meadow albedos and the leaf transmittance
- Laurent Bousquet, Sophie Lachérade, Stéphane Jacquemoud and Ismaël Moya, ["Leaf BRDF measurements and model for specular and diffuse components differentiation"](https://doi.org/10.1016/j.rse.2005.07.005), Remote Sensing of Environment 2005 – the leaves' specular reflection

### Post-processing

- Jorge Jimenez, ["Next Generation Post Processing in Call of Duty: Advanced Warfare"](https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare), SIGGRAPH 2014 (Advances in Real-Time Rendering in Games) – the bloom and the Karis average
- Troy Sobotka, [AgX](https://github.com/sobotka/AgX), and Benjamin Wrensch, ["Minimal AgX Implementation"](https://iolite-engine.com/blog_posts/minimal_agx_implementation), 2023 – the tone mapping
- Reinhard et al., ["Photographic Tone Reproduction for Digital Images"](https://doi.org/10.1145/566654.566575), ACM TOG (SIGGRAPH 2002) – the compressed radiance for the MSAA resolve

### Assets and libraries

- [cgltf](https://github.com/jkuhlmann/cgltf) (Johannes Kuhlmann) – the glTF loader
- [Dear ImGui](https://github.com/ocornut/imgui) (Omar Cornut) – the UI and the loading screen
- [ImPlot](https://github.com/epezent/implot) (Evan Pezent) – the timing graphs
- [Taskflow](https://github.com/taskflow/taskflow) (Tsung-Wei Huang, Dian-Lun Lin, Chun-Xun Lin and Yibo Lin, ["Taskflow: A Lightweight Parallel and Heterogeneous Task Graph Computing System"](https://doi.org/10.1109/TPDS.2021.3104255), IEEE TPDS 2022) – the parallel loading: the crowns' occlusion and the shader compilation
- [Open Sans](https://fonts.google.com/specimen/Open+Sans) (Steve Matteson, SIL Open Font License) – the UI font
- [Zuujis free game assets](https://github.com/zuujis-cc0/free-game-assets-aircraft) (CC0) – the Cessna 208 Caravan in the fly-by
