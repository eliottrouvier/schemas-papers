import { ModuleSpec } from '../types/diagram';
import { sdpaModule } from './sdpa';
import { mhaModule } from './mha';
import { gqaModule } from './gqa_kv_cache';
import { swaModule } from './swa';
import { ropeModule } from './rope';
import { transformerSwigluModule } from './transformer_swiglu';
import { flashAttentionModule } from './flash_attention';
import { normsModule } from './norms';
import { softmaxCeModule } from './softmax_ce';
import { samplingModule } from './sampling';
import { clipContrastiveModule } from './clip_contrastive';
import { loraModule } from './lora';
import { vitPatchModule } from './vit_patch';
import { conv2dIm2colModule } from './conv2d_im2col';
import { adamwModule } from './adamw';
import { bpeModule } from './bpe';

export const MODULES: ModuleSpec[] = [
  sdpaModule,
  mhaModule,
  gqaModule,
  swaModule,
  ropeModule,
  transformerSwigluModule,
  flashAttentionModule,
  normsModule,
  softmaxCeModule,
  samplingModule,
  clipContrastiveModule,
  loraModule,
  vitPatchModule,
  conv2dIm2colModule,
  adamwModule,
  bpeModule,
];
