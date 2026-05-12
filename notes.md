1. _process_candidates (warmup block, ~line 854) — restored the _prefill_done guard from your earlier code. When warmup=True and    
  do_prefill already ran, skip the redundant _engine.prefill([0, candidate_min)) call. This benefits both baseline _validate_tree and 
  pipeline _grow_tree(prefill=True).                                                                                                  
                                                                                                                                      
  2. generate_with_router (line 3101) — stopped resetting self._engine, self._prefill_done, and self._prefill_logits. The engine KV   
  cache populated by do_prefill (and extend_prefix if used) is now preserved into generate(). Tree rebuild stays — it's just          
  lightweight bookkeeping over the (possibly extended) prefix tokens.                                                                 
                                                                                                                                      
  Net effect when router + pipeline both enabled:                                                                                     
  - do_prefill() runs concurrently with the router (~30-40ms saved by overlap, as designed).                                          
  - generate_with_router() no longer discards that work.                                                                              
  - Pipeline bootstrap's _grow_tree(prefill=True) skips the edge re-prefill (saves ~40ms).                                            
  - Server still gets prefill=True, prefix=self._prompt on the bootstrap verify RPC — server prefill RTT still overlaps with bootstrap
   fills (phase2 win intact).                                                                                                         
  - The candidate forward at [end-1] still runs, but it's a single forward and writes the same KV values to the same slot — harmless. 
                                                                                                                                      
  Note: _grow_tree(prefill=True)'s candidate forward will overwrite KV at slot end-1 with identical values. If you'd rather skip that 
  single forward and reuse self._prefill_logits, that's a deeper refactor of _process_candidates's return path — let me know if you   
  want it. 