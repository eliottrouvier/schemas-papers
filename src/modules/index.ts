import { ModuleSpec } from '../types/diagram';
import { sdpaModule } from './sdpa';
import { mhaModule } from './mha';
import { gqaModule } from './gqa_kv_cache';
import { ropeModule } from './rope';
import { transformerSwigluModule } from './transformer_swiglu';
import { normsModule } from './norms';
import { softmaxCeModule } from './softmax_ce';
import { samplingModule } from './sampling';
import { loraModule } from './lora';
import { vitPatchModule } from './vit_patch';
import { conv2dIm2colModule } from './conv2d_im2col';
import { adamwModule } from './adamw';
import { flashAttentionModule } from './flash_attention';
import { bpeModule } from './bpe';
import { clipContrastiveModule } from './clip_contrastive';

export const MODULES: ModuleSpec[] = [
  sdpaModule,
  mhaModule,
  gqaModule,
  ropeModule,
  transformerSwigluModule,
  normsModule,
  softmaxCeModule,
  samplingModule,
  loraModule,
  vitPatchModule,
  conv2dIm2colModule,
  adamwModule,
  flashAttentionModule,
  bpeModule,
  clipContrastiveModule,
];
