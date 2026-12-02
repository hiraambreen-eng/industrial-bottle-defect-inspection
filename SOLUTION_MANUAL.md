# Solution Manual

## Pehla milestone

`load_sample.py` asli bottle sample ka path script ki location se banata hai. `cv2.imread` PNG ko pixel array mein decode karta hai. `IMREAD_UNCHANGED` se file ke channels preserve hote hain. `image.shape` se height aur width milti hain. `cv2.imwrite` isi array ko PNG mein save karta hai. Agar decode ya save fail ho, script error ke saath rukti hai.

`.venv` is project ki Python dependencies alag rakhti hai. Windows par `.venv\Scripts\python.exe` seedha use karne se PowerShell activation ki zaroorat nahi hoti.

## Interview practice

- `image.shape` mein height aur width kis order mein hoti hain?
- Image decode aur defect detection ki verification mein kya farq hai?

## Doosra milestone · Grayscale aur ECC alignment

1. `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` se `good_00.png` aur `good_01.png` ko load kiya. Grayscale har pixel ke color channels ko aik brightness value mein combine karta hai. `good_00` fixed reference hai aur `good_01` moving image hai.
2. Notebook pehle `cv2.absdiff` se pixel differences dekhta hai. White background ko threshold karke `findContours` se outer boundaries nikalta hai, phir `contourArea` se sab se bari boundary select aur `drawContours` se overlay karta hai. Yeh diagnostic hai. ECC demo grayscale inputs seedhe use karta hai. Notebook ka 5 × 5 `GaussianBlur` baad ke tolerance-map step mein aligned images ko smooth karta hai.
3. `findTransformECC` mein ECC ka matlab Enhanced Correlation Coefficient hai. Yeh brightness patterns ki similarity maximize karke best fit dhoondta hai. Search identity matrix se shuru hoti hai aur 100 iterations ya 0.00001 ke stopping tolerance tak chalti hai.
4. `warpAffine` har output pixel ke liye moving image mein sampling location nikalta hai. 2 × 3 matrix ka left 2 × 2 hissa rotation, scale aur shear ko combine karta hai. Last column coordinate translation hai. `WARP_INVERSE_MAP` ke saath matrix output/reference coordinates se moving image ki taraf map hoti hai. `INTER_LINEAR` fractional coordinates par neighbouring pixels se brightness estimate karta hai. Image ke bahar white fill use hota hai.
5. `absdiff` per-pixel absolute error deta hai. MAE in errors ka average hai. Dono scores ke liye aik hi 804,421 pixels use hue aur warp ke border-fill wale pixels exclude hue. Lower MAE ka matlab is pair mein brightness patterns zyada closely match karte hain. Glass reflections aur interpolation bhi score ko affect karte hain.

Notebook ka setup 900 × 900 top-down photos, white background aur roughly centered bottles use karta hai. Bottle rim par brightness tez change hoti hai, is liye kuch pixels ka offset bhi difference map mein ring bana sakta hai. Similar camera angle aur chhota starting offset affine ECC ke liye munasib hain. Glass ki reflections alignment ke baad bhi reh sakti hain.

### Verified run

`.\.venv\Scripts\python.exe align_sample.py` pass hua. MAE 9.489070 se 6.927543 hua aur ECC correlation 0.990313 thi. Aligned image aur comparison figure `results/alignment/` mein save hue.

### Interview practice

- Fixed aur moving image identify karein aur samjhayen ke rim offset subtraction ko kaise affect karta hai.
- Identity initialization, 2 × 3 matrix aur `WARP_INVERSE_MAP` ki coordinate direction explain karein.
- ECC optimization score aur before/after MAE ka farq batayen. Samjhayen ke MAE ke liye common pixels kyun use kiye.

## Teesra milestone · Normal reference model

1. Notebook ki tarah sorted good references mein se `good_00.png` ko base rakha. Baqi 9 images ko Milestone 02 wale affine ECC se align kiya. Identity se shuru kiya, maximum 100 iterations aur epsilon 1e-5 rakha. Bilinear warp ki white fill sirf display aur raw stack mein reh sakti hai. Statistics us fill ko exclude karti hain.
2. Har aligned grayscale image ko float32 mein convert karke 5 × 5 Gaussian blur lagaya. SigmaX=0 par OpenCV kernel se sigma select karta hai. Brightness ko 0–1 mein rescale nahi kiya. Notebook poori warped image use karta hai. Yahan valid mask se woh samples bhi exclude kiye jin ke 5 × 5 blur neighbourhood mein warp fill aa sakti thi.
3. Har pixel (x,y) par V valid images ka set hai, n = |V| hai aur I_i smoothed image ki brightness hai. Actual equations:

   - Mean: mu(x,y) = sum(I_i(x,y), i in V) / n
   - Population standard deviation: std(x,y) = sqrt(sum((I_i(x,y) - mu(x,y))^2, i in V) / n)
   - Tolerance: T(x,y) = max(std(x,y), 2 grayscale levels)

Pixel-wise mean ka matlab aik hi aligned location ki brightness ka average hai. Multiple good bottles chahiye kyun ke aik photo mein rim ki chamak kisi aur good bottle se different ho sakti hai. Standard deviation batati hai ke us location par good bottles ki brightness aam tor par kitni phaili hui hai. Sirf aik photo se subtraction karne par reflection false alarm de sakti hai. Tolerance zyada ho to us location par utna hi brightness difference kam unusual samjha jayega. Baad mein notebook |I - mu| / T use karta hai. Yahan sirf mu aur T banaye. Floor 2 tolerance ko zero ya bohat chhota honay se bachata hai. Low-count border locations par estimate kam reliable hai, khaas tor par jahan sirf base ka sample hai.

### Verified run

`build_normal_model.py` ne 10 good images process ki. Base ke ilawa 9 alignments pass aur 0 fail hue. Stack (10, 900, 900) hai. Mean aur tolerance (900, 900) hain. Mean range 32.866–255.000 aur tolerance 2.000–72.120 hai. 788,800 / 810,000 pixels par sab 10 samples valid thay. Numeric model aur teen PNG previews `results/normal_model/` mein save hue.

## Chautha milestone · Defect detection aur OK/NOK

1. `inspect_defects.py` existing model se fixed base, mean, tolerance aur sample count read karta hai. Har test image affine ECC se base ke saath align hoti hai. Phir float32 mein 5 × 5 Gaussian blur lagta hai, sigmaX=0. ECC ya input error CSV mein record hota hai aur sample unclassified rehta hai.
2. Agar S aligned aur smoothed test image hai, mu normal mean hai aur T tolerance hai, to D(x,y) = |S(x,y) − mu(x,y)| aur z(x,y) = D(x,y) / T(x,y). Aik hi difference high-tolerance area mein kam unusual hota hai. Tez ya nayi reflection phir bhi z > 6 kar sakti hai.
3. Valid region V mein sirf woh pixels hain jahan model ke sab 10 samples valid thay aur test blur ka poora footprint synthetic border fill se bacha. Candidate mask M0 = V AND (z > 6). Final mask M = V AND Open7×7(M0). Square kernel sab ones hai. Opening pehle erosion se chhote marks hatati hai, phir dilation surviving regions ko wapas expand karti hai. Edge par valid mask detections aur counts kam kar sakta hai.
4. P = sum(M) flagged pixels ka count hai, jahan M boolean hai. P > 500 par NOK, warna OK. False positive mein good bottle reject hoti hai. False negative mein defective bottle pass ho jati hai. Thresholds notebook Step 3 se liye aur tune nahi kiye.

Verified run mein 12/12 images align hui aur 12/12 predictions filename labels se match hui. NOK ko positive maan kar TP=9, TN=3, FP=0, FN=0, precision=1.00 aur recall=1.00. `good_00.png` mein 49 pixels flag hue lekin bottle ka final verdict sahi OK tha. Filename labels se har flagged pixel ki haqeeqat verify nahi ki ja sakti. Yeh chhote bundled subset par preliminary result hai.

`predictions.csv` mein per-image count, verdict, ECC correlation, valid pixel count aur error field hain. Sab 60 PNGs reopen hui aur do runs mein same output hashes mile. Model aur source images preserve rahin. Uniform image se ECC error path bhi check hua.

## Full evaluation, dashboard aur testing

`evaluate_full_dataset.py` official train/test layout, 900 × 900 dimensions aur category plus filename se mask pairing verify karta hai. Decoded pixels ka hash exact duplicates pakarta hai. Near-duplicates ke liye visual review chahiye. Ground truth ko isi ECC matrix se nearest-neighbor warp karte hain taake mask binary rahe aur aligned prediction ke saath same grid par ho. Pixel counts valid region ke andar nikaltay hain. IoU = TP / (TP + FP + FN). Precision = TP / (TP + FP) aur recall = TP / (TP + FN). Zero denominator par JSON mein null aata hai. Alignment fail ho to unclassified row alag count hoti hai. Official split par run complete hua. Neeche results diye gaye hain.

`streamlit_app.py` upload bytes ko OpenCV se decode karta hai aur `inspect_defects.inspect_image` call karta hai. `load_model` saved base, mean aur tolerance read karta hai. Dashboard locally images aur verdict dikhata hai aur report CSV deta hai. Galat dimensions, corrupt file ya ECC failure aaye to doosri images phir bhi process hoti hain.

Debugging ke liye pehle dekhein ke `normal_model.npz` generate hui hai, phir image size aur framing check karein. Difference heatmap mein bright rim ho to aligned preview aur ECC result dekhein. Reflections bhi bright responses de sakti hain. Morphological opening chhote noise spots aur kuch asli chhote defects dono hata sakti hai.

### Interview sawal aur jawab

- **ECC kyun?** Chand pixels ka shift bhi rim par bara difference bana deta hai. ECC affine transform se brightness patterns align karta hai.
- **Tolerance map kyun?** Rim ki chamak good bottles mein bhi vary karti hai. Same raw difference high-variation area mein chhota anomaly score deta hai.
- **Opening kya karti hai?** Erosion ke baad dilation hoti hai. Jo structure 7 × 7 kernel ko survive nahi karta woh mask se hat sakta hai.
- **Pixel aur bottle thresholds mein kya farq hai?** z > 6 candidate pixels select karta hai. Opening ke baad P > 500 poori bottle reject karta hai.
- **12/12 se industrial accuracy claim kyun nahi?** Chhota curated subset camera, lighting aur production variation ko cover nahi karta. Full official evaluation aur independent deployment validation alag checks hain.

Fresh environment mein bundled CSV ka SHA-256 purane run se match hua. Streamlit AppTest ne aik good image, aik broken image aur aik corrupt upload se dashboard check kiya. Dono valid images ke verdicts, 8 image panels, corrupt input ka error aur CSV control verify hue. HTTP health check 200 tha. Yeh pehla automated dashboard check tha.

### Official MVTec Bottle run

Archive se 209 train images, 83 test images aur 63 binary defect masks validate huay. Mask filename aur category se match hua aur sab 900 × 900 thay. Hash check mein official test images ka model-building set ya official train set se exact grayscale overlap nahi mila. Hash se edited ya nearly identical images verify nahi hotin.

83 ECC alignments pass huin. 75 verdicts sahi thay. 20 good bottles mein 2 reject huin. 22 small breaks mein 3 miss hue, 20 large breaks mein sab catch hue, aur 21 contamination cases mein 3 miss hue. Image precision 96.61%, recall 90.48%, specificity 90.00%, F1 93.44% aur false-alarm rate 10.00% tha. Thresholds z > 6, opening 7 × 7 aur P > 500 same rahe.

Localization ke liye 63 defective images ke valid pixels pool kiye. Pixel precision 96.48%, recall 26.68% aur IoU 26.43% thi. Yani jo pixels detector ne flag kiye un mein aksar actual defect tha, magar annotation ka bara hissa miss hua. Large breaks ki image-level recall 100% thi, jabke pixel recall sirf 5.17% thi. Aik defect ka chhota sa hissa bhi image reject karne ke liye kaafi ho sakta hai. Validity mask ne aligned ground truth ke 853 defect pixels exclude kiye. Kisi bhi false-negative image mein mapped annotation validity mask se exclude nahi hui.

Good/019 ka overlay rim par flagged arcs dikhata hai. Reflection ya alignment ka halka residual mumkin hai. Contamination/019 mein ground truth nazar aati hai aur final mask mein zero flagged pixels hain. Overlay ki bunyaad par exact cause confirm nahi hua. Raw lighting ya positioning ke controlled tests is run ka hissa nahi thay.

### Browser verification

Existing virtual environment mein Streamlit dashboard khola aur official categories ki chaar files aik batch mein upload ki. Good/010 par NOK aur 1,697 pixels, broken_small/005 par OK aur 278, broken_large/000 par NOK aur 5,380, aur contamination/019 par OK aur zero pixels aaye. Sab verdicts aur counts official CSV se match hue. Har file ke chaar image panels load hue. Corrupt PNG par Unclassified ka decode error dikha. Automated test ne report ke paanch CSV rows verify kiye. Browser download completion verify nahi hui.
