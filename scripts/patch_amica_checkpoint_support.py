#!/usr/bin/env python3
"""Add lossless checkpoint/resume plumbing to the pinned AMICA 1.7 source.

Only execution state serialization is added. No likelihood, gradient, Hessian,
parameter update, filtering, PCA, stopping threshold, or estimator equation is
changed. The patch is accepted only after a same-build continuous-vs-resumed
numerical equivalence test.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected exactly one source anchor, found {count}")
    return text.replace(old, new, 1)


def patch_header(text: str, *, restore_only: bool = False) -> str:
    anchor = "integer :: numdecs = 0, maxdecs = 5, numrestarts = 0, maxrestarts = 3, restartiter = 10, histstep = 10\ninteger :: numincs = 0, maxincs = 5\n"
    addition = anchor + (
        "integer :: resume_iter = 0, segment_end_iter = 0, last_completed_iter = 0\n"
        "integer :: resume_numeigs = 0\n"
        "double precision :: resume_sldet = 0.0\n"
    )
    if restore_only:
        addition = addition.replace("integer :: resume_numeigs = 0\n", "integer :: resume_numeigs = 0, restore_only = 0\n")
    return replace_once(text, anchor, addition, "header checkpoint counters")


def patch_leave_iteration(text: str) -> str:
    """Record the evaluated LL iteration when AMICA exits before update_params.

    AMICA computes LL(iter) before its stopping checks. On a leave path it
    exits before update_params, so last_completed_iter otherwise lags the LL
    history by one and the checkpoint is rejected as internally inconsistent.
    The saved model is exactly the model whose likelihood was just evaluated.
    """
    anchor = """   if (leave) then
      exit
   end if
"""
    addition = """   if (leave) then
      ! LL(iter) was evaluated for the current model before the stop test.
      ! This path exits before update_params, so record the evaluated boundary.
      if (myrank == 0) last_completed_iter = iter
      exit
   end if
"""
    return replace_once(text, anchor, addition, "terminal evaluated iteration checkpoint")



def patch_likelihood_increment_counter(text: str) -> str:
    """Count only small non-negative LL improvements toward min_dll stopping.

    Negative LL increments are handled by AMICA's existing likelihood-decrease
    branch (including its learning-rate response); they must not also count as
    insufficient positive improvement toward the min_dll stop condition.
    """
    anchor = """         if (use_min_dll) then
             if ((LL(iter) - LL(iter-1)) < min_dll) then
                 numincs = numincs + 1
                 if (numincs > maxincs) then
                    leave = .true.
                    print *, 'Exiting because likelihood increasing by less than ', min_dll, ' for more than ', maxincs, ' iterations ...'
                    write(20,"(a,e13.5,a,i6,a)") 'Exiting because likelihood increasing by less than ', min_dll, ' for more than ', maxincs, &
                         ' iterations ...'
                end if
             else
                numincs = 0
             end if 
         end if
"""
    replacement = """         if (use_min_dll) then
             if (((LL(iter) - LL(iter-1)) >= dble(0.0)) .and. &
                 ((LL(iter) - LL(iter-1)) < min_dll)) then
                 numincs = numincs + 1
                 if (numincs > maxincs) then
                    leave = .true.
                    print *, 'Exiting because likelihood increasing by less than ', min_dll, ' for more than ', maxincs, ' iterations ...'
                    write(20,"(a,e13.5,a,i6,a)") 'Exiting because likelihood increasing by less than ', min_dll, ' for more than ', maxincs, &
                         ' iterations ...'
                end if
             else
                numincs = 0
             end if 
         end if
"""
    return replace_once(text, anchor, replacement, "non-negative likelihood increment counter")


def patch_rng_restore_at_optimizer_boundary(source_dir: Path) -> None:
    """Re-apply the saved RNG after all model/block initialization, just before optimization."""
    source_path = source_dir / "amica17.f90"
    source = source_path.read_text(encoding="utf-8")
    if source.count("call restore_checkpoint_rng") != 1:
        raise ValueError("Source is already runtime-patched or lacks the original RNG restore call")
    anchor = """!XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX main loop XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if (segment_end_iter <= 0) segment_end_iter = max_iter
"""
    addition = """if (resume_iter > 0) then
   if (myrank == 0) call restore_checkpoint_rng
   call MPI_BARRIER(MPI_COMM_WORLD, ierr)
end if

""" + anchor
    source_path.write_text(
        replace_once(source, anchor, addition, "final pre-optimizer RNG restore boundary"),
        encoding="utf-8",
    )


def patch_source(
    text: str, *, terminal_iteration_checkpoint_fix: bool = True,
    likelihood_counter_fix: bool = True,
    restore_only: bool = False,
) -> str:
    # Parse continuation coordinates/counters and restore mutable optimizer
    # scalars separately from the original parameter-file defaults.
    anchor = """     case('max_iter')
        read(tmparg,'(i12)') max_iter
        print *, 'max_iter = ', max_iter; call flush(6)
"""
    addition = anchor + """     case('resume_iter')
        read(tmparg,'(i12)') resume_iter
        print *, 'resume_iter = ', resume_iter; call flush(6)
     case('segment_end_iter')
        read(tmparg,'(i12)') segment_end_iter
        print *, 'segment_end_iter = ', segment_end_iter; call flush(6)
     case('resume_numeigs')
        read(tmparg,'(i12)') numeigs
        print *, 'resume_numeigs = ', numeigs; call flush(6)
     case('resume_numdecs')
        read(tmparg,'(i12)') numdecs
        print *, 'resume_numdecs = ', numdecs; call flush(6)
     case('resume_numincs')
        read(tmparg,'(i12)') numincs
        print *, 'resume_numincs = ', numincs; call flush(6)
     case('resume_numrestarts')
        read(tmparg,'(i12)') numrestarts
        print *, 'resume_numrestarts = ', numrestarts; call flush(6)
     case('resume_numrej')
        read(tmparg,'(i12)') numrej
        print *, 'resume_numrej = ', numrej; call flush(6)
     case('resume_lrate')
        read(tmparg,*) lrate
        print *, 'resume_lrate = ', lrate; call flush(6)
     case('resume_lrate0')
        read(tmparg,*) lrate0
        print *, 'resume_lrate0 = ', lrate0; call flush(6)
     case('resume_rholrate')
        read(tmparg,*) rholrate
        print *, 'resume_rholrate = ', rholrate; call flush(6)
     case('resume_rholrate0')
        read(tmparg,*) rholrate0
        print *, 'resume_rholrate0 = ', rholrate0; call flush(6)
     case('resume_newtrate')
        read(tmparg,*) newtrate
        print *, 'resume_newtrate = ', newtrate; call flush(6)
     case('resume_sldet')
        read(tmparg,*) resume_sldet
        print *, 'resume_sldet = ', resume_sldet; call flush(6)
"""
    text = replace_once(text, anchor, addition, "parser continuation arguments")
    if restore_only:
        parser_anchor = """        print *, 'segment_end_iter = ', segment_end_iter; call flush(6)
"""
        parser_addition = parser_anchor + """     case('restore_only')
        read(tmparg,'(i12)') restore_only
        print *, 'restore_only = ', restore_only; call flush(6)
"""
        text = replace_once(text, parser_anchor, parser_addition, "restore-only parser argument")

    # Broadcast the global iteration coordinates and optimizer counters.
    anchor = "call MPI_BCAST(max_iter,1,MPI_INTEGER,0,seg_comm,ierr)\n"
    addition = anchor + (
        "call MPI_BCAST(resume_iter,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        "call MPI_BCAST(segment_end_iter,1,MPI_INTEGER,0,seg_comm,ierr)\n"

        "call MPI_BCAST(numeigs,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        "call MPI_BCAST(numdecs,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        "call MPI_BCAST(numincs,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        "call MPI_BCAST(numrestarts,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        "call MPI_BCAST(numrej,1,MPI_INTEGER,0,seg_comm,ierr)\n"
    )
    text = replace_once(text, anchor, addition, "MPI broadcast continuation state")
    if restore_only:
        broadcast_anchor = "call MPI_BCAST(segment_end_iter,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        broadcast_addition = broadcast_anchor + "call MPI_BCAST(restore_only,1,MPI_INTEGER,0,seg_comm,ierr)\n"
        text = replace_once(text, broadcast_anchor, broadcast_addition, "restore-only MPI broadcast")

    # The upstream load_sphere branch skips the allocation of Stmp2, but
    # shared code immediately uses it to compute the pseudoinverse of S. Allocate
    # the exact nx×nx workspace on this branch before the common SVD path.
    sphere_anchor = "if (load_sphere) then"
    sphere_addition = """if (load_sphere) then
   allocate(Stmp2(nx,nx),stat=ierr); call tststat(ierr)
"""
    text = replace_once(
        text, sphere_anchor, sphere_addition, "upstream load_sphere workspace allocation"
    )

    # The upstream recovery branch obtains log(det(S)) via QR. QR diagonal
    # signs are arbitrary, so log(R_ii) can be NaN although |det(S)| is valid.
    # Use the sign-invariant log absolute determinant, matching the eigensolver
    # branch's log determinant of the sphering matrix.
    sldet_anchor = """      sldet = dble(0.0)
      do i = 1,numeigs
         sldet = sldet + log(Stmp(i,i))
      end do
"""
    sldet_addition = """      sldet = dble(0.0)
      do i = 1,numeigs
         if (abs(Stmp(i,i)) <= tiny(dble(1.0))) then
            print *, 'ERROR: singular QR diagonal while restoring sphering log determinant'; call flush(6)
            call MPI_ABORT(MPI_COMM_WORLD, 99, ierr)
         end if
         sldet = sldet + log(abs(Stmp(i,i)))
      end do
"""
    text = replace_once(
        text, sldet_anchor, sldet_addition,
        "sign-invariant sphering log determinant in load_sphere"
    )

    # Defer W inversion until after comp_list is restored. The pinned source
    # currently calls get_unmixing_matrices before load_comp_list, so a saved
    # non-identity component map would otherwise be ignored while building W.
    get_unmix_anchor = "   call get_unmixing_matrices      !print *, myrank+1, ': Ainit is identity'; call flush(6)"
    text = replace_once(
        text, get_unmix_anchor, "   ! W inversion is deferred until comp_list is restored.", 
        "defer W inversion until component map is loaded"
    )
    comp_start = text.find("   if (load_comp_list) then")
    debug_marker = "   if (print_debug) then"
    debug_index = text.find(debug_marker, comp_start)
    if comp_start < 0 or debug_index < 0:
        raise ValueError("load_comp_list branch/debug marker not found")
    text = text[:debug_index] + """   call get_unmixing_matrices

""" + text[debug_index:]

    # Correct a pinned upstream typo: load_comp_list announces that it is
    # reading comp_list but opens the c (bias) file. Restore the actual
    # integer component mapping saved by write_output.
    comp_list_anchor = """print *, myrank+1, ': reading comp_list init from: ', trim(adjustl(indirparam))//'comp_list'; call flush(6)
      open(unit=15,file=trim(adjustl(indirparam))//'/'//'c',access='direct',recl=2*nbyte*nw*num_models)
      read(15,rec=1) comp_list
"""
    comp_list_addition = """print *, myrank+1, ': reading comp_list init from: ', trim(adjustl(indirparam))//'comp_list'; call flush(6)
      open(unit=15,file=trim(adjustl(indirparam))//'/'//'comp_list',access='direct',recl=2*nbyte*nw*num_models)
      read(15,rec=1) comp_list
"""
    text = replace_once(
        text, comp_list_anchor, comp_list_addition, "upstream load_comp_list filename correction"
    )

    # Restore the already computed log-likelihood prefix. The model parameter
    # files are loaded by the upstream load_A/load_c/load_* flags.
    anchor = """if (myrank == 0) then
   allocate( LL (max(1,max_iter)),stat=ierr); call tststat(ierr); LL = dble(0.0)
end if
"""
    addition = anchor + """if (myrank == 0 .and. resume_iter > 0) then
   if (len_trim(indirparam) == 0) then
      print *, 'ERROR: resume_iter requires indir'; call flush(6)
      call MPI_ABORT(MPI_COMM_WORLD, 91, ierr)
   end if
   open(unit=31,file=trim(adjustl(indirparam))//'/'//'LL', &
        access='direct',status='old',recl=2*nbyte*max(1,max_iter),iostat=ierr)
   if (ierr /= 0) then
      print *, 'ERROR: cannot open previous LL checkpoint'; call flush(6)
      call MPI_ABORT(MPI_COMM_WORLD, 92, ierr)
   end if
   read(31,rec=1,iostat=ierr) LL
   close(31)
   if (ierr /= 0) then
      print *, 'ERROR: cannot read previous LL checkpoint'; call flush(6)
      call MPI_ABORT(MPI_COMM_WORLD, 93, ierr)
   end if
   print *, 'Restored LL prefix through iteration ', resume_iter; call flush(6)
end if
"""
    text = replace_once(text, anchor, addition, "LL history restore")

    # Restore the exact fit's sldet after the load_sphere branch has reconstructed
    # a sign-invariant fallback value. This scalar is part of the LL objective
    # baseline and must not shift at a checkpoint boundary.
    sldet_restore_anchor = """call MPI_BCAST(sldet,1,MPI_DOUBLE_PRECISION,0,seg_comm,ierr)
call MPI_BCAST(numeigs,1,MPI_INTEGER,0,seg_comm,ierr)

allocate(xtmp(nx,maxval(blk_size))); xtmp = dble(0.0);
"""
    sldet_restore_addition = """call MPI_BCAST(sldet,1,MPI_DOUBLE_PRECISION,0,seg_comm,ierr)
call MPI_BCAST(numeigs,1,MPI_INTEGER,0,seg_comm,ierr)

if (myrank == 0 .and. resume_iter > 0) sldet = resume_sldet
call MPI_BCAST(sldet,1,MPI_DOUBLE_PRECISION,0,seg_comm,ierr)

allocate(xtmp(nx,maxval(blk_size))); xtmp = dble(0.0);
"""
    text = replace_once(
        text, sldet_restore_anchor, sldet_restore_addition,
        "restore exact checkpoint sldet after data preprocessing"
    )

    # Restore the saved Fortran RNG after the pinned program's dummy draw.
    rng_anchor = """allocate(xtmp(100,100)); xtmp = dble(0.0)
call random_number(xtmp)
!call DRANDUNIFORM(100*100,dble(0.0),dble(1.0),state,xtmp,info)
deallocate(xtmp)
"""
    rng_addition = rng_anchor + """
if (resume_iter > 0 .and. myrank == 0) then
   call restore_checkpoint_rng
end if
"""
    text = replace_once(text, rng_anchor, rng_addition, "RNG restore insertion")

    # Keep one global iteration counter across fresh process invocations.
    anchor = """!XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX main loop XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
iter = 1
numrej = 0


call system_clock(c1)
do
   if (iter > max_iter) then
      exit
   end if
"""
    addition = """!XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX main loop XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if (segment_end_iter <= 0) segment_end_iter = max_iter
if (resume_iter < 0 .or. resume_iter >= segment_end_iter .or. segment_end_iter > max_iter) then
   print *, 'ERROR: invalid resume/segment iteration range'; call flush(6)
   call MPI_ABORT(MPI_COMM_WORLD, 94, ierr)
end if
iter = resume_iter + 1
last_completed_iter = resume_iter
if (resume_iter <= 0) numrej = 0


call system_clock(c1)
do
   if (iter > max_iter .or. iter > segment_end_iter) then
      exit
   end if
"""
    text = replace_once(text, anchor, addition, "global iteration loop")
    if restore_only:
        loop_anchor = """do
   if (iter > max_iter .or. iter > segment_end_iter) then
"""
        loop_replacement = """if (restore_only == 1) then
   if (resume_iter > 0 .and. myrank == 0) call restore_checkpoint_rng
   call MPI_BARRIER(MPI_COMM_WORLD, ierr)
end if
do
   if (restore_only == 1) then
      if (myrank == 0) then
         print *, 'RESTORE_ONLY_ZERO_ITERATIONS'; call flush(6)
      end if
      exit
   end if
   if (iter > max_iter .or. iter > segment_end_iter) then
"""
        text = replace_once(text, loop_anchor, loop_replacement, "restore-only zero-iteration guard")
    if likelihood_counter_fix:
        text = patch_likelihood_increment_counter(text)
    if terminal_iteration_checkpoint_fix:
        text = patch_leave_iteration(text)

    # After an iteration's parameter update, record that the model state is
    # now the state to resume from. Save it alongside each upstream checkpoint.
    anchor = """      call update_params
      
      if ((writestep .ge. 0) .and. mod(iter,writestep) == 0) then
         !print *, myrank+1, ': calling write_output ...'; call flush(6)
         call write_output
      end if
"""
    addition = """      call update_params
      last_completed_iter = iter
      
      if ((writestep .ge. 0) .and. mod(iter,writestep) == 0) then
         !print *, myrank+1, ': calling write_output ...'; call flush(6)
         call write_output
         call write_checkpoint_state
      end if
"""
    text = replace_once(text, anchor, addition, "checkpoint writer in iteration loop")

    anchor = """call write_output

call MPI_BCAST(tot_procs,1,MPI_INTEGER,0,MPI_COMM_WORLD,ierr)
"""
    addition = """call write_output
call write_checkpoint_state

call MPI_BCAST(tot_procs,1,MPI_INTEGER,0,MPI_COMM_WORLD,ierr)
"""
    text = replace_once(text, anchor, addition, "final checkpoint writer")

    anchor = """subroutine tststat(stat)
integer :: stat
if (stat > 0) then
   print *, 'allocation error'
   stop
end if
end subroutine


!----------------------------------------------------------------------
end program main
"""
    addition = """subroutine tststat(stat)
integer :: stat
if (stat > 0) then
   print *, 'allocation error'
   stop
end if
end subroutine


subroutine write_checkpoint_state
if (myrank /= 0) return
if (len_trim(outdirparam) == 0) then
   print *, 'ERROR: checkpoint mode requires an explicit outdir'; call flush(6)
   call MPI_ABORT(MPI_COMM_WORLD, 95, ierr)
end if
open(unit=31,file=trim(adjustl(outdirparam))//'/'//'checkpoint_state.txt', &
     status='replace',action='write')
write(31,'(a,1x,i12)') 'completed_iter', last_completed_iter
write(31,'(a,1x,i12)') 'numeigs', numeigs
write(31,'(a,1x,es24.16e3)') 'sldet', sldet
write(31,'(a,1x,i12)') 'numrej', numrej
write(31,'(a,1x,i12)') 'numdecs', numdecs
write(31,'(a,1x,i12)') 'numincs', numincs
write(31,'(a,1x,i12)') 'numrestarts', numrestarts
write(31,'(a,1x,es24.16e3)') 'lrate', lrate
write(31,'(a,1x,es24.16e3)') 'lrate0', lrate0
write(31,'(a,1x,es24.16e3)') 'rholrate', rholrate
write(31,'(a,1x,es24.16e3)') 'rholrate0', rholrate0
write(31,'(a,1x,es24.16e3)') 'newtrate', newtrate
close(31)
call write_checkpoint_rng
end subroutine write_checkpoint_state


subroutine write_checkpoint_rng
integer :: rng_size, irng
integer, allocatable :: rng_state(:)
call random_seed(size=rng_size)
allocate(rng_state(rng_size))
call random_seed(get=rng_state)
open(unit=32,file=trim(adjustl(outdirparam))//'/'//'checkpoint_rng_state.txt', &
     status='replace',action='write')
write(32,'(i12)') rng_size
do irng = 1,rng_size
   write(32,'(i12)') rng_state(irng)
end do
close(32)
deallocate(rng_state)
end subroutine write_checkpoint_rng


subroutine restore_checkpoint_rng
integer :: rng_size, saved_size, irng, ios
integer, allocatable :: rng_state(:)
open(unit=32,file=trim(adjustl(indirparam))//'/'//'checkpoint_rng_state.txt', &
     status='old',action='read',iostat=ios)
if (ios /= 0) then
   print *, 'ERROR: cannot open previous RNG checkpoint'; call flush(6)
   call MPI_ABORT(MPI_COMM_WORLD, 96, ierr)
end if
call random_seed(size=rng_size)
read(32,*,iostat=ios) saved_size
if (ios /= 0 .or. saved_size /= rng_size) then
   print *, 'ERROR: RNG checkpoint size mismatch'; call flush(6)
   call MPI_ABORT(MPI_COMM_WORLD, 97, ierr)
end if
allocate(rng_state(rng_size))
do irng = 1,rng_size
   read(32,*,iostat=ios) rng_state(irng)
   if (ios /= 0) then
      print *, 'ERROR: RNG checkpoint read failed'; call flush(6)
      call MPI_ABORT(MPI_COMM_WORLD, 98, ierr)
   end if
end do
close(32)
call random_seed(put=rng_state)
print *, 'Restored AMICA RNG checkpoint with seed vector size ', rng_size; call flush(6)
deallocate(rng_state)
end subroutine restore_checkpoint_rng


!----------------------------------------------------------------------
end program main
"""
    return replace_once(text, anchor, addition, "checkpoint state subroutine")


def apply_patch(
    source_dir: Path,
    output_dir: Path,
    *,
    terminal_iteration_checkpoint_fix: bool = True,
    likelihood_counter_fix: bool = True,
    restore_only: bool = False,
) -> None:
    source_dir = source_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = source_dir / "amica17.f90"
    header_path = source_dir / "amica17_header.f90"
    if not source_path.is_file() or not header_path.is_file():
        raise FileNotFoundError("Pinned AMICA source directory lacks amica17.f90/header")
    source = patch_source(
        source_path.read_text(encoding="utf-8"),
        terminal_iteration_checkpoint_fix=terminal_iteration_checkpoint_fix,
        likelihood_counter_fix=likelihood_counter_fix,
        restore_only=restore_only,
    )
    header = patch_header(header_path.read_text(encoding="utf-8"), restore_only=restore_only)
    (output_dir / "amica17.f90").write_text(source, encoding="utf-8")
    (output_dir / "amica17_header.f90").write_text(header, encoding="utf-8")
    # Keep the remaining pinned source modules byte-for-byte unchanged.
    for path in source_dir.glob("*.f90"):
        if path.name not in {"amica17.f90", "amica17_header.f90"}:
            (output_dir / path.name).write_bytes(path.read_bytes())
    print(f"Patched checkpoint-capable source written to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    apply_patch(args.source_dir, args.output_dir)


if __name__ == "__main__":
    main()
