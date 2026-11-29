# Contoh Hasil Pengenalan Ucapan (Format Spesifikasi Bagian 5.C)

Model: `openai/whisper-small` fine-tuned (5-fold speaker-independent CV, `beam_size=5`).

| Kategori | Audio / Ujaran | Penutur / Dialek | Transkripsi Referensi | Prediksi Model | WER | CER |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| Best (Exact / Near-Perfect) | `K1_S01-T02-20102026_0016` | K1_S01 (non-native, Jawa) | yen wis awan lan ana wektu istirahat biasane aku mangan awan | yen wis awan lan ana wektu istirahat biasane aku mangan awan | 0.0% | 0.0% |
| Best (Exact / Near-Perfect) | `K1_S10-T02-20102026_0012` | K1_S10 (native, Jawa Jogja) | visite kuwi biasane dadi wiwitan kegiatan ing rumah sakit | visite kuwi biasane dadi wiwitan kegiatan ing rumah sakit | 0.0% | 0.0% |
| Typical (Around Median WER) | `K1_S01-T01-20102026_0009` | K1_S01 (non-native, Jawa) | ing kana aku bisa ngobrol ngombe kopi utawa ombenan liyane lan ngaso saka kegiatan saben dina | ing karna aku bisa ngobrol ngombe kopi utawa ombenan liyane lan ngaso saka kagetan sabenina | 25.0% | 6.5% |
| Typical (Around Median WER) | `K1_S01-T02-20102026_0010` | K1_S01 (non-native, Jawa) | nanging wektu perjalanan uga gumantung karo kahanan dalan | nanging wektu perjalanan uga gumantung karo katahan ndalan | 25.0% | 5.3% |
| Typical (Around Median WER) | `K1_S01-T03-20102026_0003` | K1_S01 (non-native, Jawa) | nalika isih esuk banget aku lan kanca kancaku menyang pantai kanggo ndelok sunrise utawa srengenge munggah | nalika isih esuk banget aku lan kanca kacaku menyang pantai kanggo ndelok susan ra ish utawa srengenge munggah | 25.0% | 6.6% |
| High OOV / Rare Words | `K1_S10-T04-20102026_0008` | K1_S10 (native, Jawa Jogja) | medsmotion kuwi lomba keilmiahan paling gedhe ing fk uns | nah metz motion kuwi womba keil miahan panggede ing fkwen | 100.0% | 28.6% |
| High OOV / Rare Words | `K1_S10-T04-20102026_0010` | K1_S10 (native, Jawa Jogja) | aku uga tau nampa penghargaan mahasiswa berprestasi ing malam apresiasi fk uns lan dadi awardee beasiswa cendekia baznas | aku ugo to nempa pengarga masih suar berbestasi ing malah nepresiyasi fko wis nes lan dadi uwur di basis suar jenegi abas | 100.0% | 35.0% |
| Audio Event (Noise/Truncated/Unclear) | `K1_S03-T02-20102026_0028` | K1_S03 (native, Jawa Solo) | mulih mulih wes ra wes ra ono suarane wes entek | mbuli mbulih wis sak wis sak noso ora nek santek ngono | 110.0% | 55.3% |
| Audio Event (Noise/Truncated/Unclear) | `K1_S08-T01-20102026_0007` | K1_S08 (native, Jawa Jogja) | dinggo boto sakben dinane | tinggo butuh sakbendinane | 100.0% | 20.0% |
| Worst Case | `K1_S10-T04-20102026_0024` | K1_S10 (native, Jawa Jogja) | aku percaya ilmu lan pengalaman kudu mlaku bareng | kupercaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku percaya yo mulang pengalaman kudu mlaku per | 637.5% | 649.0% |
| Worst Case | `K1_S06-T04-20102026_0034` | K1_S06 (native, Jawa Jogja) | assalamualaikum warahmatullahi wabarakatuh matur nuwun | salam aleykum barang nerbar katur matur ngun | 120.0% | 42.6% |
