# Rule base: gaussian-nie_tan-r12-o0-bin-cb2-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

1. **IF** x position is mostly strongly negative **AND** x velocity is mostly strongly negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~100%, fire right engine [raw +1.99, +2.00]  
   _support 0.15, dominant in 27% of states_
11. **IF** y height is mostly high **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~100%, fire left engine [raw +1.89, -1.61]  
   _support 0.14, dominant in 31% of states_
6. **IF** y velocity is mostly strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine off, fire left engine [raw -0.06, -1.01]  
   _support 0.13, dominant in 10% of states_
3. **IF** y height is mostly very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -1.39, +2.00]  
   _support 0.12, dominant in 1% of states_
12. **IF** y height is mostly very low **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~72%, fire right engine [raw +0.43, +1.06]  
   _support 0.11, dominant in 22% of states_
7. **IF** y height is medium to very high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine off, fire left engine [raw -2.00, -2.00]  
   _support 0.09, dominant in 2% of states_
10. **IF** y height is mostly high **AND** x velocity is mostly strongly positive **AND** y velocity is near zero to strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine off, fire left engine [raw -1.73, -2.00]  
   _support 0.08, dominant in 5% of states_
9. **IF** y height is very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **THEN** main engine off, fire right engine [raw -2.00, +0.85]  
   _support 0.05, dominant in 2% of states_
5. **IF** x velocity is mostly strongly negative **AND** y velocity is near zero to strongly positive **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -1.91, +1.97]  
   _support 0.05, dominant in 0% of states_
4. **IF** y height is mostly very low **AND** x velocity is mostly strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~100%, fire left engine [raw +1.88, -1.53]  
   _support 0.05, dominant in 0% of states_
2. **IF** y velocity is near zero to strongly positive **THEN** main engine ON ~61%, fire right engine [raw +0.22, +0.86]  
   _support 0.02, dominant in 0% of states_
8. **IF** angular velocity is strongly positive **THEN** main engine ON ~100%, fire left engine [raw +1.22, -0.74]  
   _support 0.01, dominant in 0% of states_
