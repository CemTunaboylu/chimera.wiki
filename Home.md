Welcome to the chimera wiki! Here, we will have technical details of some implementations. 


##Lowering let bindings with tuple patterns

A let binding with tuple pattern is binding multiple identifiers at once to the right-hand-side expression via. tuple pattern matching. The parsed let binding will be held as a composite binding. Each tuple as a pattern is grouped as a `Pattern`, and whatever the right-hand-side expression is, it is enveloped as a single expression. The let binding with composite `Pattern`s of AST is lowered into the HIR let binding as destructured bindings i.e. each element in tuple pattern is transformed into a single binding. E.g.:

Let's consider the following binding:
```rust 
let ((r,g,b), mut alpha) = pixel.get_colors();
```

_note that the function call implies the return value of the `get_colors()` method is in the form `((<value>,<value>,<value>), <value>)`._

The 4 variables that are being bound will be bound as follows:
```rust
   let __tmp_4..24 = pixel.get_colors();  // the span is the span of the tuple pattern that the tmp binding is formed for
   let __tmp_5..12 = __tmp_4..24[0];  
   let r = __tmp_5..12[0];
   let g = __tmp_5..12[1];
   let b = __tmp_5..12[2];
   let aplha = __tmp_4..24[1];
```

The `lower_let_binding` method of HIRBuilder lowers AST let bindings as follows:
- In case of a binding with a pattern with single identifier, we directly bind it to the expression. It is important to note that the expression that are bound to will be given the span of the whole let binding.
- In case of a binding with tuple patterns, we destructure the composite binding in a DFS manner, destructuring first the nested composite bindings until a single identifier is found. Each 'recursion' i.e. the descent within the nested tuple patterns, introduces a new temporary binding of the corresponding expression. When a pattern is a tuple pattern, we save at which pattern we were at, the temporary variable index, the new span (span of the tuple pattern that is being destructured, in this case the outer tuple), and the patterns that we were destructuring. Let us go through the lowering phase of the above binding. 

Let stack have the state as:
- current index which denotes the location of the current Pattern/Identifier that is being bound,
- the temporary variable to index to 
- the patterns that we have left to bind

```rust
let ((r,g,b), mut alpha) = pixel.get_colors();               
    | 
    t_0                                   |      bindings = [let __tmp_4..24 = pixel.get_colors()]  
                                          |      stack = []
                                          |      ix = 0
                                          |      tmp = '__tmp_4..24' 
                                          |      patterns = [(r,g,b), alpha]   

let ((r,g,b), mut alpha) = pixel.get_colors();               
     | 
     t_1                                  |      bindings = [  
                                          |                  let __tmp_4..24 = pixel.get_colors(),
                                          |                  let __tmp_5..12 = __tmp_4..24[0],
                                          |                                 // __tmp_4..24[0] is the old ix, the one put on the stack
                                          |                 ]
                                          |      stack = [{ 
                                          |         ix: 0,
                                          |         tmp: '__tmp_4..24',
                                          |         patterns = [alpha]
                                          |               }]  
                                          |      ix = 0
                                          |      tmp = '__tmp_4..24' 

                                          |      patterns = [r,g,b]      

let ((r,g,b), mut alpha) = pixel.get_colors();               
      | 
     t_2                                  |      bindings = [  
                                          |                  let __tmp_4..24 = pixel.get_colors(),
                                          |                  let __tmp_5..12 = __tmp_4..24[0],
                                          |                  let r =  __tmp_5..12[ix=0]
                                          |                 ]
                                          |      stack = [{ 
                                          |         ix: 0,
                                          |         tmp: '__tmp_4..24',
                                          |         patterns = [alpha]
                                          |               }]  
                                          |      ix = 0 -> ix += 1
                                          |      tmp = '__tmp_4..24' 
                                          |      patterns = [g,b]   

...

let ((r,g,b), mut alpha) = pixel.get_colors();               
          | 
         t_4                              |      bindings = [  
                                          |                  let __tmp_4..24 = pixel.get_colors(),
                                          |                  let __tmp_5..12 = __tmp_4..24[0],
                                          |                  let r =  __tmp_5..12[ix=0],
                                          |                  let g =  __tmp_5..12[ix=1],
                                          |                  let b =  __tmp_5..12[ix=2]
                                          |                 ]
                                          |      stack = [{ 
                                          |         ix: 0,
                                          |         tmp: '__tmp_4..24',
                                          |         patterns = [alpha]
                                          |               }]  
                                          |      ix = 2 -> ix += 1
                                          |      tmp = '__tmp_4..24' 
                                          |      patterns = [] 

let ((r,g,b), mut alpha) = pixel.get_colors();               
           | 
          t_5                             |      bindings = [  
                                          |                  let __tmp_4..24 = pixel.get_colors(),
                                          |                  let __tmp_5..12 = __tmp_4..24[0],
                                          |                  let r =  __tmp_5..12[ix=0],
                                          |                  let g =  __tmp_5..12[ix=1],
                                          |                  let b =  __tmp_5..12[ix=2]
                                          |                 ]
                                          |      stack = []  
                                          |      ix = 0 -> ix += 1
                                          |      tmp = '__tmp_4..24' 
                                          |      patterns = [alpha] 

let ((r,g,b), mut alpha) = pixel.get_colors();               
                   | 
                  t_6                     |      bindings = [  
                                          |                  let __tmp_4..24 = pixel.get_colors(),
                                          |                  let __tmp_5..12 = __tmp_4..24[0],
                                          |                  let r =  __tmp_5..12[ix=0],
                                          |                  let g =  __tmp_5..12[ix=1],
                                          |                  let b =  __tmp_5..12[ix=2],
                                          |                  let mut alpha =  __tmp_4..24[ix=1],
                                          |                 ]
                                          |      stack = []  
                                          |      ix = 1 -> ix += 1
                                          |      tmp = '__tmp_4..24' 
                                          |      patterns = [] 
```



