const throughputObservations = [
  {
    "job": "109602",
    "label": "Original SAMP baseline",
    "completed": "2026-10-31T18:18:05-04:00",
    "seconds": 9.096162292989902,
    "samp": 54035.9751912955,
    "record": 54035.9751912955,
    "digital": 361604.46066833055
  },
  {
    "job": "117979",
    "label": "Embedding/head row reuse",
    "completed": "2026-11-02T20:18:19-05:00",
    "seconds": 4.182064666994847,
    "samp": 117530.46381111964,
    "record": 117530.46381111964,
    "digital": 361507.7712654449
  },
  {
    "job": "120788",
    "label": "Bound-management retry reuse",
    "completed": "2026-11-03T13:28:11-05:00",
    "seconds": 3.453418529476039,
    "samp": 142328.53498778632,
    "record": 142328.53498778632,
    "digital": 359263.2967550766
  },
  {
    "job": "120888",
    "label": "First-round bound-management preparation",
    "completed": "2026-11-03T13:54:07-05:00",
    "seconds": 3.3518852705019526,
    "samp": 146639.86393734586,
    "record": 146639.86393734586,
    "digital": 359575.3981388207
  },
  {
    "job": "121291",
    "label": "Cached bound-management row classification",
    "completed": "2026-11-03T15:12:58-05:00",
    "seconds": 2.677037091983948,
    "samp": 183605.97298849354,
    "record": 183605.97298849354,
    "digital": 360032.09570565075
  },
  {
    "job": "121426",
    "label": "Fused negative log-likelihood",
    "completed": "2026-11-03T15:47:06-05:00",
    "seconds": 2.486233490984887,
    "samp": 197696.6370142859,
    "record": 197696.6370142859,
    "digital": 361650.1479966045
  },
  {
    "job": "123351",
    "label": "Sparse row path",
    "completed": "2026-11-04T01:25:43-05:00",
    "seconds": 2.558307792467531,
    "samp": 192126.99951397197,
    "record": 197696.6370142859,
    "digital": 360289.68665198085
  },
  {
    "job": "129266",
    "label": "Fused loss row statistics",
    "completed": "2026-11-09T11:25:56-05:00",
    "seconds": 2.46211081801448,
    "samp": 199633.58123594796,
    "record": 199633.58123594796,
    "digital": 361645.41057024495
  },
  {
    "job": "139569",
    "label": "Autograd-thread row metadata",
    "completed": "2026-11-10T01:26:43-05:00",
    "seconds": 2.4302528399857692,
    "samp": 202250.5608934411,
    "record": 202250.5608934411,
    "digital": 359848.79546206887
  },
  {
    "job": "149264",
    "label": "Combined bound management and row-statistics loss",
    "completed": "2026-11-12T12:19:22-05:00",
    "seconds": 2.3369701514966437,
    "samp": 210323.61054556922,
    "record": 210323.61054556922,
    "digital": 359897.4171970271
  },
  {
    "job": "159067",
    "label": "Parallel final ADC",
    "completed": "2026-11-15T18:02:09-05:00",
    "seconds": 1.957950585987419,
    "samp": 251038.0004059808,
    "record": 251038.0004059808,
    "digital": 359672.7867835604
  },
  {
    "job": "159874",
    "label": "ADC branch selection",
    "completed": "2026-11-15T23:48:45-05:00",
    "seconds": 1.9460589899972547,
    "samp": 252571.9942336863,
    "record": 252571.9942336863,
    "digital": 359873.4321367074
  },
  {
    "job": "160123",
    "label": "ADC random-number ownership partitions",
    "completed": "2026-11-16T01:32:18-05:00",
    "seconds": 1.8597334729856811,
    "samp": 264295.9365628326,
    "record": 264295.9365628326,
    "digital": 361812.45616369403
  },
  {
    "job": "160979",
    "label": "Event-based DAC buffer pool",
    "completed": "2026-11-16T12:16:40-05:00",
    "seconds": 1.7913565816354204,
    "samp": 274384.23206130543,
    "record": 274384.23206130543,
    "digital": 361309.5888765847
  },
  {
    "job": "161128",
    "label": "Eight-partition ADC",
    "completed": "2026-11-16T13:07:38-05:00",
    "seconds": 1.81453015348807,
    "samp": 270880.0396924523,
    "record": 274384.23206130543,
    "digital": 361596.9580471483
  },
  {
    "job": "162259",
    "label": "Cached ADC mapping scalars",
    "completed": "2026-11-16T19:19:32-05:00",
    "seconds": 1.7705027846439572,
    "samp": 277616.0558814615,
    "record": 277616.0558814615,
    "digital": 360760.8169026233
  },
  {
    "job": "162350",
    "label": "Reused Gaussian-noise trigonometric results",
    "completed": "2026-11-16T19:45:02-05:00",
    "seconds": 1.7672930112581304,
    "samp": 278120.2646470539,
    "record": 278120.2646470539,
    "digital": 360838.20356372633
  },
  {
    "job": "163694",
    "label": "Ordered DAC compaction",
    "completed": "2026-11-17T03:31:06-05:00",
    "seconds": 1.726085933860194,
    "samp": 284759.86644579837,
    "record": 284759.86644579837,
    "digital": 361456.8139796352
  },
  {
    "job": "163926",
    "label": "Warp-row DAC compaction",
    "completed": "2026-11-17T05:23:59-05:00",
    "seconds": 1.699770651180932,
    "samp": 289168.4237861806,
    "record": 289168.4237861806,
    "digital": 361584.59038055444
  },
  {
    "job": "164195",
    "label": "Weight-load locality",
    "completed": "2026-11-17T07:29:30-05:00",
    "seconds": 1.647374167815239,
    "samp": 298365.73232895706,
    "record": 298365.73232895706,
    "digital": 361497.6317575155
  },
  {
    "job": "164452",
    "label": "PTX ordered scan, confirmation",
    "completed": "2026-11-17T09:22:27-05:00",
    "seconds": 1.7376666995370407,
    "samp": 282862.0702295519,
    "record": 298365.73232895706,
    "digital": 359731.6081448531
  },
  {
    "job": "164862",
    "label": "CPU performance policy, first run",
    "completed": "2026-11-17T11:11:25-05:00",
    "seconds": 1.6272833352603342,
    "samp": 302049.42762556236,
    "record": 302049.42762556236,
    "digital": 361519.4269130696
  },
  {
    "job": "164973",
    "label": "CPU performance policy, second run",
    "completed": "2026-11-17T11:22:29-05:00",
    "seconds": 1.6305822174428173,
    "samp": 301438.34192601027,
    "record": 302049.42762556236,
    "digital": 361501.04788851825
  },
  {
    "job": "169853",
    "label": "First classifier replicate",
    "completed": "2026-11-19T12:26:04-05:00",
    "seconds": 1.6163973290081644,
    "samp": 304083.6502134045,
    "record": 304083.6502134045,
    "digital": 361605.912377205
  },
  {
    "job": "169878",
    "label": "Prespecified confirmation",
    "completed": "2026-11-19T12:36:15-05:00",
    "seconds": 1.7009412878983174,
    "samp": 288969.4097597701,
    "record": 304083.6502134045,
    "digital": 358795.54996144795
  }
];
